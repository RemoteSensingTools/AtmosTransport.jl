using Test
import AtmosTransport as AT
include(joinpath(pkgdir(AT), "scripts", "preprocessing", "reschedule_cs_binary.jl"))

const PRE = AT.Preprocessing
const CS = PRE.CubedSphereTarget
const MD = AT.MetDrivers
const PAR = AT.Parameters

# Header of a GEOS native binary; rescheduling must keep it for the load-time gate.
const GEOS_PROVENANCE = Dict{String, Any}(
    PAR.GEOS_NATIVE_BINARY_MARKER_KEY => "identity",
    PAR.GEOS_MASS_FLUX_CONVENTION_KEY => PAR.GEOS_MASS_FLUX_CONVENTION,
    PAR.GEOS_MASS_FLUX_FACE_HUMIDITY_KEY => "centered")

# A closed four-cell circulation on panel 1. Every donor has 100 kg and
# exports amount kg per half sequence. No net change over a complete step.
function write_circulation(path, FT; bad_seam = false, bad_endpoint = false)
    n, nz = 6, 6
    vc = AT.HybridSigmaPressure(zeros(FT, nz+1), collect(range(FT(0), FT(1); length = nz+1)))
    panels(shape...) = ntuple(_ -> zeros(FT, shape...), 6)
    writer = MD.open_streaming_cs_transport_binary(path, n, 6, nz, 2, vc;
        planet_radius = AT.Parameters.EARTH_RADIUS, FT, steps_per_window = 4,
        include_flux_delta = true, mass_basis = :dry,
        surface_pressure_basis = AT.DrySurfacePressure(), extra_header = GEOS_PROVENANCE)
    for amount in (0, 30)
        am, bm, cm = panels(n+1,n,nz), panels(n,n+1,nz), panels(n,n,nz+1)
        am[1][4,3,:] .= amount
        am[1][4,4,:] .= -amount
        bm[1][4,4,:] .= amount
        bm[1][3,4,:] .= -amount
        bad_seam && (am[1][1,2,1] = 1)
        dm = panels(n,n,nz)
        bad_endpoint && (dm[1][2,2,1] = 1)
        window = (; m = ntuple(_ -> fill(FT(100), n,n,nz), 6), am, bm, cm, dm,
                  ps = ntuple(_ -> fill(FT(90_000), n,n), 6))
        MD.write_streaming_cs_window!(writer, window, n, 6)
    end
    MD.close_streaming_transport_binary!(writer)
end

@testset "Courant schedule for split PPM" begin
    for bad in (true, 0.0, -1, 1.0, Inf, NaN)
        @test_throws ArgumentError PRE.SweepCourant(bad)
    end
    # Simultaneous X and Y throughflow costs two split steps, six
    # with a combined budget. Each direction is applied twice.
    faces = ((30., -30., 0., 0.), (30., -30., 0., 0.), (0., 0., 0., 0.))
    @test ceil(Int, @inferred CS._step_demand(100., faces, 4, 0.95)) == 2
    throughflow = (fill(30., 2,1,1),)
    combined = PRE.verify_substep_positivity_cs!((fill(100., 1,1,1),), throughflow,
        (permutedims(only(throughflow), (2,1,3)),), (zeros(1,1,2),))
    @test combined.ratio ≈ 1.2
    @test ceil(Int, 4 * combined.ratio / 0.95) == 6
    # The last X sweep exports from a depleted donor (100 kg down to 20 kg).
    drain = ((0., -10., 0., 0.), faces[3], faces[3])
    @test ceil(Int, CS._step_demand(100., drain, 4, 0.95)) == 1
    @test ceil(Int, CS._step_demand(100., drain, 4, 0.55)) == 2
    for FT in (Float32, Float64)
        mktempdir() do dir
            src = joinpath(dir, "original.bin")
            out = joinpath(dir, "scheduled.bin")
            write_circulation(src, FT)
            original = read(src)
            @test PRE.reschedule_cs_binary(src, joinpath(dir,"copy.bin")).steps == [4,4]
            result = PRE.reschedule_cs_binary(src, out, PRE.SweepCourant())
            @test result.steps == [1,2]
            @test result.peak ≈ 0.6 atol = eps(FT)
            # Binaries derived from a GEOS native binary keep its mass-flux provenance.
            for path in (joinpath(dir, "copy.bin"), out)
                reader = MD.TransportBinaryReader(path; FT)
                raw = reader.header.raw_header
                close(reader)
                @test all(((k, v),) -> get(raw, k, nothing) == v, GEOS_PROVENANCE)
            end
            # The documented converter example must reproduce the typed policy.
            example = joinpath(pkgdir(AT), "config", "examples", "sweep_courant.toml")
            destdir = joinpath(dir, "example")
            reschedule_files([example, destdir, src])
            @test read(joinpath(destdir, basename(src))) == read(out)
            @test read(src) == original
            @test_throws "already exists" PRE.reschedule_cs_binary(src, src)
            @test_throws "already exists" PRE.reschedule_cs_binary(src, out)
            @test PRE.reschedule_cs_binary(src, joinpath(dir,"low.bin"), PRE.SweepCourant(0.5)).steps == [1,3]
            driver = MD.TransportBinaryDriver(out; FT, Hp = 3, validate_replay = true)
            try
                @test MD.uses_binary_substep_contract(driver)
                @test MD.steps_per_window_schedule(driver) == [1,2]
                @test driver.reader.header.poisson_balance_target_scale_by_window == [0.5,0.25]
                @test MD.load_window!(driver.reader, 2).am[1][4,3,2] == 60
                h = driver.reader.header.raw_header
                for change in (Dict("sweep_courant_max" => 0.99),
                               Dict("payload_sections" => [h["payload_sections"]; "dam"]))
                    @test_throws "invalid split_sweep_schedule" MD.BinaryFormat.validate_transport_contract!(
                        merge(h, change))
                end
                grid = AT.driver_grid(driver)
                mesh = grid.horizontal
                m = AT.load_transport_window(driver, 1).air_mass
                state = AT.CubedSphereState(AT.DryBasis, mesh, m; tracer = map(copy, m))
                fluxes = AT.allocate_face_fluxes(mesh, 6; basis = AT.DryBasis)
                model(s) = AT.TransportModel(state, fluxes, grid, s)
                @test_throws "split PPM" AT.DrivenSimulation(model(AT.UpwindScheme()), driver)
                scheme = AT.PPMScheme(; vertical = AT.Operators.Advection.FV3ScalarProfile())
                @test_throws "reset" AT.DrivenSimulation(model(scheme), driver; air_mass_reset_mode = :none)
                checked = AT.TransportModel(state, fluxes, grid, scheme;
                    binary_cfl_check = AT.Operators.BinaryCFLCheck())
                @test_throws "combined budget" AT.DrivenSimulation(checked, driver)
                sim = AT.DrivenSimulation(model(scheme), driver)
                schedule = AT.CSStepSchedule(sim)
                @test schedule.binary_substeps && schedule.steps_per_window == [1,2]
                AT.run!(sim)
                @test all(x -> all(==(FT(100)), view(x, 4:9,4:9,:)), AT.get_tracer(sim.model.state, :tracer))
            finally
                close(driver)
            end
            for kw in ((; bad_seam = true), (; bad_endpoint = true))
                bad = joinpath(dir,"bad.bin")
                write_circulation(bad, FT; kw...)
                dest = joinpath(dir,"invalid.bin")
                for policy in (PRE.CombinedCourant(), PRE.SweepCourant())
                    message = haskey(kw, :bad_seam) ? "seam" : "replay"
                    @test_throws message PRE.reschedule_cs_binary(bad, dest, policy)
                    @test !ispath(dest)
                end
            end
        end
    end
end
