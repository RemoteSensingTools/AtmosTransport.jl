# ATMOSTR_RUN_SWEEP_REPLAY_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=<UUID> julia --project=benchmarking test/diagnostic/test_sweep_replay_gpu.jl
using Test
if get(ENV, "ATMOSTR_RUN_SWEEP_REPLAY_GPU_TESTS", "0") == "1"
    # Run with the benchmarking project and a selected CUDA device.
    using CUDA
    using Adapt
    include(joinpath(@__DIR__, "..", "helpers", "cs_adjoint_step_plan.jl"))
    CUDA.allowscalar(false)
    with_graphs(f; enabled=false) = AT.Operators.Advection.with_sweep_replay(f, CUDA.CUDABackend(); enabled)
    const FV = AT.Operators.Advection.FV3ScalarProfile
    const scheme = AT.PPMScheme(; vertical = FV())

    function device_simulation(c, rate=1.0)
        cpu = _simulation(c; rate_scale = rate)
        model = Adapt.adapt(CuArray, cpu.model)
        return AT.DrivenSimulation(model, cpu.driver; physics_cadence = c.cadence,
                                   air_mass_reset_mode = c.reset, prefetch_windows = false)
    end

    bits(a::AbstractArray) = copy(reinterpret(UInt8, vec(Array(a))))
    bits(t::Union{Tuple,NamedTuple}) = map(bits, t)
    bits(x) = x
    function snapshot(s)
        m = s.model
        return (s.time, s.iteration, bits(m.state.air_mass), bits(m.state.tracers_raw),
                bits(SP.operator_state(m.emissions)), bits(SP.operator_state(m.workspace.diffusion_ws)))
    end

    function trajectory(c, rate)
        sim = device_simulation(c, rate)
        return map(1:sum(c.steps)) do i
            AT.step!(sim)
            snapshot(sim)
        end
    end

    @testset "Task-scoped replay of both PPM sweep blocks" begin
        c = Case(; scheme, diffusion = :split, steps = [6, 6, 7])
        direct = with_graphs(() -> map(r -> trajectory(c, r), (1.0, 2.0)))
        @test isempty(direct.stats)
        @test direct.value[1] != direct.value[2]
        replay = with_graphs(; enabled = true) do
            map(r -> trajectory(c, r), (1.0, 2.0))
        end
        @test replay.value == direct.value
        @test replay.stats[:boundary] == 24
        @test replay.stats[:warmups] == replay.stats[:captures] == 8
        @test replay.stats[:hits] == 36
        @test replay.stats[:invalidations] == 6
        K = AT.Architectures
        packed = K.with_cs_kernels(K.PackedCSKernels()) do
            with_graphs(() -> trajectory(c, 1.0); enabled = true)
        end
        @test packed.stats[:hits] > 0
        @test packed.value == direct.value[1]
        @test isempty(with_graphs(() -> trajectory(c, 1.0)).stats)
        fallback = with_graphs(; enabled = true) do
            AT.run!(_simulation(c))
            trajectory(Case(; scheme = AT.PPMScheme(), diffusion = :split, steps = [5, 4]), 1.0)
        end
        @test !haskey(fallback.stats, :captures)
        @test fallback.stats[:scheme] > 0
    end

    function restarted(c)
        # Start a new driver at the second window with fresh storage. Transfer
        # prognostic arrays and operator state through the checkpoint API.
        source = device_simulation(c)
        AT.run_window!(source)
        m = source.model
        fresh = device_simulation(c).model
        foreach(copyto!, fresh.state.air_mass, m.state.air_mass)
        foreach(copyto!, fresh.state.tracers_raw, m.state.tracers_raw)
        SP.restore_operator_state!(fresh.emissions, SP.operator_state(m.emissions))
        SP.restore_operator_state!(fresh.workspace.diffusion_ws, SP.operator_state(m.workspace.diffusion_ws))
        dest = AT.DrivenSimulation(fresh, source.driver; start_window=2, start_time=source.time,
                                   initialize_air_mass=false, air_mass_reset_mode=c.reset,
                                   prefetch_windows=false)
        AT.run!(dest)
        return snapshot(dest)
    end
    @testset "Replay after a restart on new buffers" begin
        c = Case(; scheme, diffusion=:split, steps=[6,6,7])
        endpoint = last(trajectory(c, 1.0))
        resumed = restarted(c)
        @test resumed[1] == endpoint[1]
        @test resumed[3:end] == endpoint[3:end]
        result = with_graphs(() -> restarted(c); enabled=true)
        @test result.value == resumed
        @test result.stats[:hits] > 0
    end

    @testset "FV3 tracer-pair workgroups on CUDA" begin
        adv = AT.Operators.Advection
        backend = adv.get_backend(CUDA.zeros(Float32, 1))
        @test adv.fv3_pair_workgroupsize(backend, Float32, 2) == (32, 2, 2)
        @test adv.fv3_pair_workgroupsize(backend, Float32, 3) == (32, 4, 1)
        @test adv.fv3_pair_workgroupsize(backend, Float64, 2) == (32, 4, 1)
    end

    @testset "Sweep signatures retain storage and scalar arguments" begin
        ext = Base.get_extension(AT, :AtmosTransportCUDAExt)
        session = (; ctx=CUDA.context())
        panels = ntuple(_ -> CUDA.zeros(Float32, 4, 4, 2), 6)
        fields = (; panels_rm_4d=panels, panels_m=panels, panels_rm_4d_buf=panels,
                  panels_m_buf=panels, panels_am=panels, panels_bm=panels, panels_cm=panels,
                  workspace=(; seam_flux=first(panels), column_scratch=last(panels)),
                  mesh=(; Nc=4, Hp=0, connectivity=:test), scheme, n_pal=1, fs_sub=1.0f0)
        mid = (; dt=10.0f0, tracer_names=(:A, :B))
        key = ext._sweep_key(session, mid, fields)
        @test key !== nothing
        K = AT.Architectures
        packed_key = K.with_cs_kernels(K.PackedCSKernels()) do
            ext._sweep_key(session, mid, fields)
        end
        @test packed_key !== key
        fill!(first(panels), 2f0)
        @test key === ext._sweep_key(session, mid, fields)
        @test key !== ext._sweep_key(session, merge(mid, (; dt=5.0f0)), fields)
        @test key !== ext._sweep_key(session, merge(mid, (; tracer_names=(:B, :A))), fields)
        for change in ((; panels_am=map(copy, panels)), (; n_pal=2), (; fs_sub=0.5f0),
                       (; scheme=AT.PPMScheme()), (; panels_cm=map(a -> similar(a, Float64), panels)))
            @test key !== ext._sweep_key(session, mid, merge(fields, change))
        end
    end

    @testset "Defer new captures during window prefetch" begin
        c = Case(; scheme, diffusion=:split, steps=[6,6,7])
        expected = trajectory(c, 1.0)
        sim = device_simulation(c)
        result = with_graphs(; enabled=true) do
            AT.step!(sim)
            AT.step!(sim)  # warm both slots
            # Model a live worker deterministically. It never touches the GPU.
            old = sim.prefetch_task
            sim.prefetch_window_index = 2
            sim.prefetch_task = Task(() -> nothing)
            try
                AT.step!(sim)
                @test snapshot(sim) == expected[3]
                schedule(sim.prefetch_task)
                wait(sim.prefetch_task)
                AT.step!(sim)
                @test snapshot(sim) == expected[4]
            finally
                sim.prefetch_window_index = 0
                sim.prefetch_task = old
            end
        end
        @test result.stats[:prefetch] == 2
        @test result.stats[:captures] == 2
    end
end
