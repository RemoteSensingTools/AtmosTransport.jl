using Test
include(joinpath(@__DIR__, "../../scripts/preprocessing/variable_gravity_cs.jl"))
include(joinpath(@__DIR__, "../fixtures/driven_cs_binary.jl"))
using AtmosTransport.Parameters: column_gravity, transport_gravity
using AtmosTransport.Observations: total_interface_pressures!

@testset "WGS84 pressure to mass round trip" begin
    law = WGS84LevelGravity([10000, 0])
    @test normal_gravity(0., 0.) ≈ 9.7803253359
    @test normal_gravity(90., 0.) ≈ 9.83218494
    for lat in (-75., 0., 75.)
        g = column_gravity(law, lat)
        @test g[1] < g[2]
        dp, q, area = [27000., 73000.], [0.001, 0.019], 1.5e7
        m = dp .* (1 .- q) .* area ./ g
        @test total_interface_pressures!(zeros(3), m, q, area, g, 0.) ≈ [0, 27000, 100000]
        @test_throws DimensionMismatch total_interface_pressures!(zeros(3), m, q, area, g[1:1], 0.)
    end
    @test transport_gravity(Dict(), 2) == STANDARD_GRAVITY
    @test_throws ArgumentError WGS84LevelGravity([0., NaN])
end

@testset "v4 CS gravity conversion and sampling metadata" begin
    mktempdir() do dir
        src = joinpath(dir, "era5_20211201.bin")
        delta = ntuple(_ -> zeros(4,4,2), 6)
        write_driven_cs_binary(src; window_dm_panels=[delta, delta])
        outdir = joinpath(dir, "variable")
        args = ["--heights", "pressure-altitude", outdir, src]
        main(args)
        @test_throws ErrorException main(args) # source and completed outputs survive retries
        before = TransportBinaryReader(src)
        after = TransportBinaryReader(joinpath(outdir, basename(src)))
        try
            law = transport_gravity(after.header.raw_header, 2)
            @test law isa WGS84LevelGravity
            mesh = load_grid(after; FT=Float64, Hp=0).horizontal
            obj = (; panel=2, i=1, j=3)
            _, lat = panel_cell_center_lonlat(mesh, obj.panel)
            met = AtmosTransport.Adjoints.CSObservationColumnMet(; p_top=0., gravity=law)
            binding = AtmosTransport.Adjoints.Inversion.ObservationBinding
            @test binding._objective_gravity(met.gravity, obj, mesh) ≈ column_gravity(law, lat[obj.i,obj.j])
            @test after.header.steps_per_window_by_window == before.header.steps_per_window_by_window
            for w in 1:2
                @test section_view(after,w,:ps) == section_view(before,w,:ps)
                m = section_view(after,w,:m)
                @test m != section_view(before,w,:m)
                @test sum(m) ≈ after.header.raw_header["gravity_target_kg"]
                @test iszero(maximum(abs, section_view(after,w,:cm)))
            end
            @test after.header.raw_header["gravity_max_replay_relative_error"] == 0
        finally
            close(after)
            close(before)
        end
    end
end
