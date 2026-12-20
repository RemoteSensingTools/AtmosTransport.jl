# Opt-in, CUDA: the fused GPU halo fill (one launch for all panel edges, one for
# all corners) writes exactly what the reference host loops write. This file
# covers CUDA only; `check_halo_fill`'s `cases` keyword selects the Float32-only
# cases a Metal run needs.
# ATMOSTR_RUN_CS_HALO_GPU_TESTS=1 ATMOSTR_CS_HALO_GPU_NAME=L40S \
# CUDA_VISIBLE_DEVICES=<authorized device> julia --project=. test/diagnostic/test_cs_halo_fill_gpu.jl
using Test
if get(ENV, "ATMOSTR_RUN_CS_HALO_GPU_TESTS", "0") != "1"
    @info "Skipping opt-in CS halo fill GPU tests"
else
    using CUDA
    expected_device = get(ENV, "ATMOSTR_CS_HALO_GPU_NAME", "A100")
    isempty(expected_device) && error("ATMOSTR_CS_HALO_GPU_NAME must name the authorized GPU")
    @assert occursin(expected_device, CUDA.name(CUDA.device())) "Wrong device for CS halo GPU tests"
    CUDA.allowscalar(false)
    include(joinpath(@__DIR__, "..", "helpers", "cs_halo_fill.jl"))
    @testset "GPU halo fill matches the reference" begin
        results = check_halo_fill(library_fill!, library_corners!, CuArray)
        @test length(results) == 48
        @test all(results)
        checks = check_packed_halos(CuArray)
        @test length(checks) == 64 && all(checks)
        be = CUDA.CUDABackend()
        @test HaloAdv.packed_halo_workgroup(be, Float32, 90) == (64, 2, 1)
        @test isnothing(HaloAdv.packed_halo_workgroup(be, Float32, 360))
        @test isnothing(HaloAdv.packed_halo_workgroup(be, Float64, 90))
        mesh = CubedSphereMesh(; Nc = 12, Hp = 3, FT = Float32)
        air = halo_fixture(Float32, 18, 5; seed = 12)
        tracers = halo_fixture(Float32, 18, 5, 4; seed = 27)
        m, r = map(CuArray, air), map(CuArray, tracers)
        @test !HaloAdv._try_packed_halos!(r, m, mesh, 1, true)
        AtmosTransport.Architectures.with_cs_kernels(AtmosTransport.PackedCSKernels()) do
            @test HaloAdv._try_packed_halos!(r, m, mesh, 1, true)
            wide = map(a -> similar(a, Float64), r)
            @test !HaloAdv._try_packed_halos!(wide, m, mesh, 1, true)
        end
        @test map(Array, m) == reference_fill_panel_halos!(air, mesh; dir = 1)
        @test map(Array, r) == reference_fill_panel_halos!(tracers, mesh; dir = 1)
    end
end
