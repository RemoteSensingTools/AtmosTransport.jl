#!/usr/bin/env julia
# ---------------------------------------------------------------------------
# Plan indexed-baking-valiant Commit 5 — GEOS → CS passthrough orchestrator
#
# Verifies:
#   1. process_day(date, ::CSGrid, ::AbstractGEOSSettings, vertical; out_path)
#      writes a v4 binary at out_path with the expected size and shape.
#   2. The binary's write-time replay gate is below the requested tolerance.
#   3. The GEOS native path column-balances fluxes to the raw dry endpoint
#      and writes a binary that closes replay against that endpoint.
#   4. `geos_native_to_face_flux!` puts MFXC/MFYC on the FV3 west/south faces
#      and takes each panel's east/north edge from the neighbour panel, and
#      `cs_total_air_fluxes_to_dry!` applies the (1 - q) face factor.
#   5. Opening a GEOS native binary without the current mass-flux convention
#      record fails with a regenerate message.
# ---------------------------------------------------------------------------

using Test
using Dates
using NCDatasets
using TOML

import AtmosTransport
using .AtmosTransport.Grids: CubedSphereMesh, GEOSNativePanelConvention, cs_corner_xyz,
                              HybridSigmaPressure, n_levels, gnomonic_panel_connectivity
using .AtmosTransport.Preprocessing: GEOSITSettings, process_day,
                                      build_target_geometry,
                                      geos_native_to_face_flux!,
                                      cs_total_air_fluxes_to_dry!,
                                      CenteredFaceHumidity, GCHPCellFaceHumidity,
                                      load_hybrid_coefficients,
                                      plan_vertical,
                                      MergeAbovePressure,
                                      CS_PANEL_COUNT
using .AtmosTransport.MetDrivers: TransportBinaryReader, CubedSphereBinaryGeometry,
                                  binary_geometry, load_window!,
                                  load_flux_delta_window!,
                                  verify_window_continuity_cs

const FT_TEST = Float64
const NC = 8
const NPANEL = 6
const NZ = 4
const MFXC_C5 = 80.0
const MFYC_C5 = -40.0

function assert_cs_window_replay(reader::TransportBinaryReader, win::Int;
                                 tol::Real = 1e-12)
    window = load_window!(reader, win)
    deltas = load_flux_delta_window!(reader, win)
    steps = reader.header.steps_per_window_by_window[win]
    m_next = ntuple(p -> window.m[p] .+ deltas.dm[p], 6)
    diag = verify_window_continuity_cs(window.m, window.am, window.bm,
                                       window.cm, m_next, steps)
    @test diag.max_rel_err < tol
    @test all(all(isfinite, panel) for panel in window.am)
    @test all(all(isfinite, panel) for panel in window.bm)
    @test all(all(isfinite, panel) for panel in window.cm)
    @test all(all(>(0), panel) for panel in m_next)
    return window
end

# Inline the synthetic fixture writers (same shape as test_geos_reader.jl;
# duplicating ~50 lines is cleaner than cross-test importing).

function _synthetic_hybrid_coefs_c5(nz::Int)
    nz == 4 || error("synthetic coefs only defined for nz=4 here")
    A = [0.0, 0.0, 0.0, 0.0, 0.0]
    B = [0.0, 0.05, 0.20, 0.55, 1.0]
    return A, B
end

function _defvar3d_c5!(ds, name, A; units::String="")
    v = defVar(ds, name, eltype(A), ("Xdim","Ydim","nf","lev","time");
               attrib = ["units" => units])
    v[:, :, :, :, :] = A
    return v
end

function _defvar2d_xyz_t_c5!(ds, name, A; units::String="")
    v = defVar(ds, name, eltype(A), ("Xdim","Ydim","nf","time");
               attrib = ["units" => units])
    v[:, :, :, :] = A
    return v
end

"""Write a synthetic GEOS-IT day under `dir`, bottom-up levels, 24-window cadence.
For replay-gate testing we default to **zero horizontal fluxes** so the
divergence is identically zero and the cm column closes trivially. Set
`mfxc_const`/`mfyc_const` to test other paths.
"""
function _write_synthetic_geosit_day_c5!(dir::String, datestr::String;
                                         qv_const::Float64 = 0.005,
                                         mfxc_const::Float64 = 0.0,
                                         mfyc_const::Float64 = 0.0,
                                         ntimes_a1::Int = 24,
                                         ntimes_i1::Int = 25)
    mkpath(dir)
    A_top, B_top = _synthetic_hybrid_coefs_c5(NZ)
    delp_per_layer_bu = Float64[]
    for k in NZ:-1:1
        ΔA = A_top[k+1] - A_top[k]
        ΔB = B_top[k+1] - B_top[k]
        push!(delp_per_layer_bu, ΔA + ΔB * 100_000.0)
    end

    a1 = joinpath(dir, "GEOSIT.$(datestr).CTM_A1.C$(NC).nc")
    NCDataset(a1, "c") do ds
        ds.dim["Xdim"] = NC
        ds.dim["Ydim"] = NC
        ds.dim["nf"]   = NPANEL
        ds.dim["lev"]  = NZ
        ds.dim["time"] = ntimes_a1
        delp_bu = fill(0.0, NC, NC, NPANEL, NZ, ntimes_a1)
        for k in 1:NZ
            delp_bu[:, :, :, k, :] .= delp_per_layer_bu[k]
        end
        _defvar3d_c5!(ds, "DELP", delp_bu;       units="Pa")
        _defvar3d_c5!(ds, "MFXC", fill(mfxc_const, NC, NC, NPANEL, NZ, ntimes_a1);
                       units="Pa m+2")
        _defvar3d_c5!(ds, "MFYC", fill(mfyc_const, NC, NC, NPANEL, NZ, ntimes_a1);
                       units="Pa m+2")
        defVar(ds, "lev", collect(1:NZ), ("lev",); attrib=["positive" => "down"])
    end

    i1 = joinpath(dir, "GEOSIT.$(datestr).CTM_I1.C$(NC).nc")
    NCDataset(i1, "c") do ds
        ds.dim["Xdim"] = NC
        ds.dim["Ydim"] = NC
        ds.dim["nf"]   = NPANEL
        ds.dim["lev"]  = NZ
        ds.dim["time"] = ntimes_i1
        _defvar2d_xyz_t_c5!(ds, "PS", fill(1000.0, NC, NC, NPANEL, ntimes_i1);
                             units="hPa")
        _defvar3d_c5!(ds, "QV", fill(qv_const, NC, NC, NPANEL, NZ, ntimes_i1);
                       units="kg kg-1")
        defVar(ds, "lev", collect(1:NZ), ("lev",); attrib=["positive" => "down"])
    end

    return a1, i1
end

function _write_synthetic_coefs_toml_c5!(path::String)
    A, B = _synthetic_hybrid_coefs_c5(NZ)
    open(path, "w") do io
        write(io, """
            [metadata]
            n_levels = $(NZ)
            n_interfaces = $(NZ + 1)

            [coefficients]
            a = $(repr(A))
            b = $(repr(B))
            """)
    end
end

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@testset "GEOS → CS passthrough" begin
    tmpdir   = mktempdir()
    daydir   = joinpath(tmpdir, "20211201")
    nextdir  = joinpath(tmpdir, "20211202")
    _write_synthetic_geosit_day_c5!(daydir,  "20211201";
                                    mfxc_const = MFXC_C5, mfyc_const = MFYC_C5)
    _write_synthetic_geosit_day_c5!(nextdir, "20211202";
                                    mfxc_const = MFXC_C5, mfyc_const = MFYC_C5)
    coef_path = joinpath(tmpdir, "synthetic_coefs.toml")
    _write_synthetic_coefs_toml_c5!(coef_path)

    settings = GEOSITSettings(
        root_dir = tmpdir, Nc = NC,
        mass_flux_dt = 450.0,
        coefficients_file = coef_path,
    )

    grid = build_target_geometry(
        Dict{String,Any}("type" => "cubed_sphere", "Nc" => NC,
                          "panel_convention" => "geos_native"),
        FT_TEST,
    )

    vertical = (
        merged_vc = load_hybrid_coefficients(coef_path),
        Nz = NZ,
        Nz_native = NZ,
    )
    merged_plan = plan_vertical(
        MergeAbovePressure(pressure_Pa = 20_000.0,
                           target_min_thickness_Pa = Inf),
        vertical.merged_vc)
    vertical_merged = (
        plan = merged_plan,
        transform = merged_plan.transform,
        merged_vc = merged_plan.merged_vc,
        native_vc = merged_plan.native_vc,
        merge_map = merged_plan.merge_map,
        groups = merged_plan.groups,
        vertical_mapping_method = :merge_above_pressure,
        Nz = merged_plan.Nz_output,
        Nz_native = merged_plan.Nz_native,
    )

    @testset "Removed closure is rejected by the workspace constructor" begin
        @test_throws r"GEOS-CS cm_closure must be .*got pfix_corrected" AtmosTransport.Preprocessing.GEOS.allocate_window_workspace(
            grid, settings, vertical, FT_TEST;
            dt_met_seconds=3600.0, cm_closure=:pfix_corrected)
    end

    # Native fluxes from a streamfunction ψ on the cell corners: the flux through
    # a face is the difference of ψ at its two corners, so every cell is
    # divergence free and a seam face gets the same value from either panel,
    # whatever the panel connectivity says. Each panel stores only its west
    # (MFXC) and south (MFYC) faces, as FV3 does.
    mesh = grid.mesh
    ψ((x, y, z)) = sin(1.3x + 0.4) + y * z + 0.7z + 0.2x * y
    ψc = ntuple(p -> [ψ(cs_corner_xyz(mesh, i, j, p)) for i in 1:NC+1, j in 1:NC+1], NPANEL)
    xface(p, i, j) = ψc[p][i, j + 1] - ψc[p][i, j]       # x face i of row j, towards +i
    yface(p, i, j) = ψc[p][i, j] - ψc[p][i + 1, j]       # y face j of column i, towards +j
    level_factor = (1.0, -2.5, 0.3, 4.0)
    native_x() = ntuple(p -> [level_factor[k] * xface(p, i, j) for i in 1:NC, j in 1:NC, k in 1:NZ], NPANEL)
    native_y() = ntuple(p -> [level_factor[k] * yface(p, i, j) for i in 1:NC, j in 1:NC, k in 1:NZ], NPANEL)
    face_scale = FT_TEST(2.0)
    function staggered(mfxc, mfyc)
        am = ntuple(_ -> fill(NaN, NC + 1, NC, NZ), NPANEL)
        bm = ntuple(_ -> fill(NaN, NC, NC + 1, NZ), NPANEL)
        geos_native_to_face_flux!(am, bm, mfxc, mfyc, mesh.connectivity, NC, NZ, face_scale)
        return am, bm
    end
    face_atol = 1e-12

    @testset "FV3 staggering: west/south faces, east/north edges from the neighbour panel" begin
        am, bm = staggered(native_x(), native_y())
        divergence = maximum(abs(am[p][i, j, k] - am[p][i + 1, j, k] + bm[p][i, j, k] - bm[p][i, j + 1, k])
                             for p in 1:NPANEL, k in 1:NZ, j in 1:NC, i in 1:NC)
        @test divergence < face_atol
        edge_error = maximum(max(abs(am[p][NC + 1, s, k] - face_scale * level_factor[k] * xface(p, NC + 1, s)),
                                 abs(bm[p][s, NC + 1, k] - face_scale * level_factor[k] * yface(p, s, NC + 1)))
                             for p in 1:NPANEL, k in 1:NZ, s in 1:NC)
        @test edge_error < face_atol
        # The gnomonic connectivity joins east/north edges to east/north
        # edges, which has no FV3 storage layout.
        @test_throws r"every east/north panel edge to meet a west/south edge" geos_native_to_face_flux!(
            staggered(native_x(), native_y())..., native_x(), native_y(),
            gnomonic_panel_connectivity(), NC, NZ, face_scale)
    end

    @testset "Total-air fluxes to dry air with a (1 - q) face factor, seams included" begin
        # The two cells sharing each face are found from the corner geometry,
        # not from the panel connectivity.
        corners = ntuple(p -> [cs_corner_xyz(mesh, i, j, p) for i in 1:NC+1, j in 1:NC+1], NPANEL)
        corner(p, i, j) = corners[p][i, j]
        cells = [(p, i, j) for p in 1:NPANEL for j in 1:NC for i in 1:NC]
        cell_faces(p, i, j) = ((corner(p, i, j), corner(p, i, j + 1)), (corner(p, i + 1, j), corner(p, i + 1, j + 1)),
                               (corner(p, i, j), corner(p, i + 1, j)), (corner(p, i, j + 1), corner(p, i + 1, j + 1)))
        same_point(u, v) = maximum(abs.(u .- v)) < 1e-9
        same_face((a, b), (c, d)) = (same_point(a, c) && same_point(b, d)) || (same_point(a, d) && same_point(b, c))
        sharing(face) = [c for c in cells if any(f -> same_face(f, face), cell_faces(c...))]
        centre(p, i, j) = sum(collect.((corner(p, i, j), corner(p, i + 1, j), corner(p, i + 1, j + 1), corner(p, i, j + 1))))
        q_start(p, i, j, k) = 0.004k + 0.003 * (1 + centre(p, i, j)[1]) + 0.002 * centre(p, i, j)[3]^2
        q_end(p, i, j, k) = q_start(p, i, j, k) + 0.001 * centre(p, i, j)[2]
        q_mean(c, k) = (q_start(c..., k) + q_end(c..., k)) / 2
        qv = ntuple(p -> [q_start(p, i, j, k) for i in 1:NC, j in 1:NC, k in 1:NZ], NPANEL)
        qv_next = ntuple(p -> [q_end(p, i, j, k) for i in 1:NC, j in 1:NC, k in 1:NZ], NPANEL)
        # (cells sharing the face, cell whose west/south face stores it in FV3)
        function face_cells(p, i, j, axis)
            shared = axis == 1 ? sharing((corner(p, i, j), corner(p, i, j + 1))) :
                                 sharing((corner(p, i, j), corner(p, i + 1, j)))
            @assert length(shared) == 2
            stored_here = axis == 1 ? i <= NC : j <= NC
            storing = stored_here ? (p, i, j) : only(c for c in shared if c[1] != p)
            return shared, storing
        end
        geometry = Dict((p, i, j, axis) => face_cells(p, i, j, axis)
                        for p in 1:NPANEL for axis in 1:2 for j in 1:NC + (axis == 2) for i in 1:NC + (axis == 1))
        expected_q(::CenteredFaceHumidity, shared, _storing, k) = sum(q_mean(c, k) for c in shared) / 2
        expected_q(::GCHPCellFaceHumidity, _shared, storing, k) = q_mean(storing, k)

        am_total, bm_total = staggered(native_x(), native_y())
        zero_q = ntuple(_ -> zeros(NC, NC, NZ), NPANEL)
        for rule in (CenteredFaceHumidity(), GCHPCellFaceHumidity())
            mfxc, mfyc = native_x(), native_y()
            cs_total_air_fluxes_to_dry!(mfxc, mfyc, zero_q, zero_q, rule, mesh.connectivity)
            @test staggered(mfxc, mfyc) == (am_total, bm_total)

            mfxc, mfyc = native_x(), native_y()
            cs_total_air_fluxes_to_dry!(mfxc, mfyc, qv, qv_next, rule, mesh.connectivity)
            am, bm = staggered(mfxc, mfyc)
            worst = 0.0
            for ((p, i, j, axis), (shared, storing)) in geometry, k in 1:NZ
                total, dry = axis == 1 ? (am_total[p][i, j, k], am[p][i, j, k]) :
                                         (bm_total[p][i, j, k], bm[p][i, j, k])
                worst = max(worst, abs(dry - (1 - expected_q(rule, shared, storing, k)) * total))
            end
            @test worst < face_atol
        end
        # A source that declared dry native fluxes would be left untouched.
        raw = (am = native_x(), bm = native_y(), qv = qv, qv_next = qv_next)
        @test AtmosTransport.Preprocessing.GEOS._native_fluxes_to_dry!(
            AtmosTransport.DryBasis(), raw, settings) === raw
        @test (raw.am, raw.bm) == (native_x(), native_y())
    end

    @testset "process_day writes a valid CS binary with reproducible bytes" begin
        out_path = joinpath(tmpdir, "out_cs.bin")
        first = process_day(Date(2021, 12, 1), grid, settings, vertical;
                            out_path = out_path,
                            dt_met_seconds = 3600.0,
                            FT = FT_TEST,
                            mass_basis = :dry,
                            replay_tol = 1e-12)
        @test isfile(out_path)
        @test first.elapsed > 0
        @test first.worst_replay_rel < 1e-12
        @test first.out_path == out_path

        # Open the binary back and confirm the header round-trips.
        reader = TransportBinaryReader(out_path; FT=FT_TEST)
        try
            @test !(:cmfmc in reader.header.payload_sections)
            @test !(:dtrain in reader.header.payload_sections)
            @test binary_geometry(reader) isa CubedSphereBinaryGeometry
            @test reader.header.geometry.Nc == NC
            @test reader.header.geometry.npanel == 6
            @test reader.header.nlevel == NZ
            @test reader.header.nwindow == 24                        # GEOS hourly
            @test reader.header.steps_per_window == 8
            @test reader.header.mass_basis === :dry
            @test reader.header.raw_header["surface_pressure_basis"] == "dry"
            @test AtmosTransport.MetDrivers.surface_pressure_basis(reader) isa
                  AtmosTransport.DrySurfacePressure
            @test reader.header.geometry.panel_convention === :geos_native
            @test :dm in reader.header.payload_sections              # delta enabled
            @test reader.header.raw_header["runtime_substep_contract"] == "binary_schedule"
            @test reader.header.raw_header["geos_mass_endpoint"] == "raw_dry_endpoint"
            @test reader.header.raw_header[AtmosTransport.Parameters.GEOS_MASS_FLUX_CONVENTION_KEY] ==
                  AtmosTransport.Parameters.GEOS_MASS_FLUX_CONVENTION
            @test reader.header.raw_header[AtmosTransport.Parameters.GEOS_MASS_FLUX_FACE_HUMIDITY_KEY] ==
                  "centered"
            @test reader.header.raw_header["geos_horizontal_balance"] ==
                  "column_poisson_to_endpoint"

            window = assert_cs_window_replay(reader, 1)
            @test any(panel -> any(x -> x != 0, panel), window.am)
            @test any(panel -> any(x -> x != 0, panel), window.bm)
        finally
            close(reader)
        end

        # Fixed-target native pin: exercises the GEOS endpoint-q path and the
        # header-radius round trip. Choosing the unpinned first endpoint as the
        # target keeps this synthetic fixture close to its original state.
        target_reader = TransportBinaryReader(out_path; FT = FT_TEST)
        target_window = AtmosTransport.MetDrivers.load_window!(target_reader, 1)
        target_kg = sum(sum(Float64, panel) for panel in target_window[1])
        close(target_reader)
        target_ps = target_kg * AtmosTransport.Parameters.STANDARD_GRAVITY /
                    (4π * grid.mesh.radius^2)
        pinned_path = joinpath(tmpdir, "out_cs_pinned.bin")
        process_day(Date(2021, 12, 1), grid, settings, vertical;
                    out_path = pinned_path, dt_met_seconds = 3600.0,
                    FT = FT_TEST, mass_basis = :dry, replay_tol = 1e-12,
                    global_mass_pin = true, global_mass_target_kg = target_kg)
        pinned_reader = TransportBinaryReader(pinned_path; FT = FT_TEST)
        try
            @test pinned_reader.header.raw_header["mass_fix_target_ps_dry_pa"] ≈
                  target_ps rtol = 1e-14
            pinned_window = AtmosTransport.MetDrivers.load_window!(pinned_reader, 1)
            held_ps = sum(sum(Float64, panel) for panel in pinned_window[1]) *
                      AtmosTransport.Parameters.STANDARD_GRAVITY /
                      (4π * pinned_reader.header.planet_radius_m^2)
            @test held_ps ≈ target_ps rtol = 2e-7
        finally
            close(pinned_reader)
        end

        second_path = joinpath(tmpdir, "out_cs_second.bin")
        second = process_day(Date(2021, 12, 1), grid, settings, vertical;
                             out_path = second_path,
                             dt_met_seconds = 3600.0,
                             FT = FT_TEST,
                             mass_basis = :dry,
                             replay_tol = 1e-12)
        @test isfile(second_path)
        @test second.out_path == second_path
        @test second.worst_replay_rel ≈ first.worst_replay_rel
        @test second.worst_replay_abs ≈ first.worst_replay_abs
        @test second.worst_replay_win == first.worst_replay_win
        @test read(second_path) == read(out_path)
        for p in 1:6
            @test second.final_m[p] == first.final_m[p]
        end

        # `write_replay_check = false` skips the gate (no worst replay window)
        # and is recorded; the transported mass is the same.
        off_path = joinpath(tmpdir, "out_cs_off.bin")
        off = process_day(Date(2021, 12, 1), grid, settings, vertical;
                          out_path = off_path, dt_met_seconds = 3600.0, FT = FT_TEST,
                          mass_basis = :dry, replay_tol = 1e-12, write_replay_check = false)
        @test off.worst_replay_win == 0
        @test all(p -> off.final_m[p] == first.final_m[p], 1:6)
        reader = TransportBinaryReader(off_path; FT = FT_TEST)
        try
            @test reader.header.raw_header["write_replay_check"] === false
        finally
            close(reader)
        end
        reader = TransportBinaryReader(out_path; FT = FT_TEST)
        try
            @test !haskey(reader.header.raw_header, "write_replay_check")
            @test reader.header.raw_header["column_balance_weights"] == "hybrid_mass"
            # Every window's column closure is recorded, within its per-cell tolerance.
            raw = reader.header.raw_header
            @test raw["column_closure_rule"] == "per_cell_8eps_incident_flux_v1"
            @test raw["column_closure_windows"] == reader.header.nwindow
            @test 0 <= raw["column_closure_residual_to_tolerance_max"] <= 1
            @test 0 <= raw["column_closure_cm_residual_to_tolerance_max"] <= 1
            closure = reader.header.column_closure
            @test closure isa AtmosTransport.MetDrivers.ColumnClosureHeader
            @test closure.windows == reader.header.nwindow
            @test closure.residual_to_tolerance_max ==
                  raw["column_closure_residual_to_tolerance_max"]
        finally
            close(reader)
        end

        # Column weights from the met source: every non-mass choice is recorded (this
        # fixture has no column mismatch, so the transported mass is the same).
        # Closures that keep the native fluxes balance nothing: the weights do
        # not apply, are not an error, and are not recorded.
        hyb_settings = GEOSITSettings(root_dir = tmpdir, Nc = NC, mass_flux_dt = 450.0,
                                      coefficients_file = coef_path,
                                      column_balance_weights = :hybrid_b)
        hyb_path = joinpath(tmpdir, "out_cs_hyb.bin")
        hyb = process_day(Date(2021, 12, 1), grid, hyb_settings, vertical;
                          out_path = hyb_path, dt_met_seconds = 3600.0, FT = FT_TEST,
                          mass_basis = :dry, replay_tol = 1e-12)
        @test hyb.worst_replay_rel < 1e-12
        @test all(p -> hyb.final_m[p] == first.final_m[p], 1:6)
        reader = TransportBinaryReader(hyb_path; FT = FT_TEST)
        try
            @test reader.header.raw_header["column_balance_weights"] == "hybrid_b"
        finally
            close(reader)
        end
        pfix_path = joinpath(tmpdir, "out_cs_pfix.bin")
        process_day(Date(2021, 12, 1), grid, hyb_settings, vertical;
            out_path = pfix_path, dt_met_seconds = 3600.0,
            FT = FT_TEST, mass_basis = :dry, cm_closure = :pressure_fixer)
        reader = TransportBinaryReader(pfix_path; FT = FT_TEST)
        try
            @test reader.header.raw_header["horizontal_balance"] == "none"
            @test !haskey(reader.header.raw_header, "column_balance_weights")
            @test !any(startswith("column_closure_"), keys(reader.header.raw_header))
            @test reader.header.column_closure === AtmosTransport.MetDrivers.NoColumnClosureHeader()
        finally
            close(reader)
        end
    end

    # Native C(2n) -> C(n) block coarsening (production: GEOS-IT C180 -> C90/C45).
    # The face amounts are block sums of the native faces; the stored mass is the
    # block sum of the native dry mass, so the global mass equals the passthrough's.
    @testset "process_day block-coarsens native GEOS fluxes to a nested target" begin
        coarse_grid = build_target_geometry(
            Dict{String,Any}("type" => "cubed_sphere", "Nc" => NC ÷ 2,
                              "panel_convention" => "geos_native"),
            FT_TEST,
        )
        coarse_path = joinpath(tmpdir, "out_cs_coarse.bin")
        coarse = process_day(Date(2021, 12, 1), coarse_grid, settings, vertical;
                             out_path = coarse_path, dt_met_seconds = 3600.0,
                             FT = FT_TEST, mass_basis = :dry, replay_tol = 1e-12)
        @test coarse.worst_replay_rel < 1e-12
        fine_reader = TransportBinaryReader(joinpath(tmpdir, "out_cs.bin"); FT = FT_TEST)
        reader = TransportBinaryReader(coarse_path; FT = FT_TEST)
        try
            @test reader.header.geometry.Nc == NC ÷ 2
            @test reader.header.nwindow == 24
            window = assert_cs_window_replay(reader, 1)
            @test any(panel -> any(x -> x != 0, panel), window.am)
            fine_window = load_window!(fine_reader, 1)
            total(w) = sum(sum(Float64, panel) for panel in w.m)
            @test total(window) ≈ total(fine_window) rtol = 1e-12
        finally
            close(reader)
            close(fine_reader)
        end
    end

    @testset "process_day supports GEOS native vertical merge above pressure" begin
        @test vertical_merged.groups == [1:2, 3:3, 4:4]
        @test vertical_merged.Nz == 3
        parsed_vertical = AtmosTransport.Preprocessing._build_native_vertical_setup(
            Dict{String, Any}("transform" => "merge_above_pressure",
                              "pressure_hPa" => 200.0),
            vertical.merged_vc,
            FT_TEST)
        @test parsed_vertical.Nz == vertical_merged.Nz
        @test parsed_vertical.groups == vertical_merged.groups

        out_path = joinpath(tmpdir, "out_cs_merged.bin")
        result = process_day(Date(2021, 12, 1), grid, settings, vertical_merged;
                             out_path = out_path,
                             dt_met_seconds = 3600.0,
                             FT = FT_TEST,
                             mass_basis = :dry,
                             replay_tol = 1e-12)
        @test isfile(out_path)
        @test result.worst_replay_rel < 1e-12

        reader = TransportBinaryReader(out_path; FT=FT_TEST)
        try
            @test reader.header.nlevel == 3
            @test reader.header.raw_header["vertical_Nz_output"] == 3
            window = assert_cs_window_replay(reader, 1)
            @test size(window.am[1], 3) == 3
            @test size(window.bm[1], 3) == 3
            @test size(window.cm[1], 3) == 4
        finally
            close(reader)
        end
    end
end

# GCHP-VDIFF winds (A3dyn U, V: eastward/northward components at the cell
# centres) are coarsened C(2n) -> C(n) as vectors. A solid-body rotation
# V(x) = Ω × x has the exact block mean Ω × x̄, so the coarse east/north
# components are known analytically; averaging u and v separately is off by
# O(|V|) in the polar-panel cells, where the local axes turn by up to 90°
# across a block. Scalars (T, QV) keep the plain area-weighted block mean.
@testset "GEOS block coarsening averages VDIFF winds as vectors" begin
    P = AtmosTransport.Preprocessing
    G = AtmosTransport.Grids
    Nsrc, Ndst, Nz = 32, 16, 2
    settings = GEOSITSettings(root_dir = mktempdir(), Nc = Nsrc, include_vdiff_fields = true)
    grid = build_target_geometry(
        Dict{String,Any}("type" => "cubed_sphere", "Nc" => Ndst,
                          "panel_convention" => "geos_native"), Float64)
    strategy = P.GEOS._geos_cs_resolution_strategy(settings, grid)
    @test strategy isa P.GEOS.GEOSCSBlockCoarsenStrategy{2}
    ws = P.GEOS._geos_strategy_workspace(strategy, settings, grid, Float64, Nz, Nz)
    fine_mesh = ws.source_mesh
    Ω = (0.3, -0.5, 1.1) .* 1e-5 .* 6.371e6     # tilted rotation axis, |V| up to ~8 m/s
    en(λ, φ) = ((-sin(λ), cos(λ), 0.0), (-sin(φ) * cos(λ), -sin(φ) * sin(λ), cos(φ)))
    function rotation_uv(mesh)
        ntuple(6) do p
            lon, lat = G.panel_cell_center_lonlat(mesh, p)
            u = zeros(mesh.Nc, mesh.Nc, Nz); v = zeros(mesh.Nc, mesh.Nc, Nz)
            for j in 1:mesh.Nc, i in 1:mesh.Nc
                λ, φ = deg2rad(lon[i, j]), deg2rad(lat[i, j])
                x = (cos(φ) * cos(λ), cos(φ) * sin(λ), sin(φ))
                e, n = en(λ, φ)
                V = G.cross3(Ω, x)
                for k in 1:Nz
                    u[i, j, k] = k * G.dot3(V, e)
                    v[i, j, k] = k * G.dot3(V, n)
                end
            end
            (u, v)
        end
    end
    fine = rotation_uv(fine_mesh)
    t = ntuple(p -> 250 .+ rand(Nsrc, Nsrc, Nz), 6)
    qv = ntuple(p -> 1e-3 .* rand(Nsrc, Nsrc, Nz), 6)
    raw = (vdiff = (u = ntuple(p -> fine[p][1], 6), v = ntuple(p -> fine[p][2], 6),
                    t = t, qv = qv),)
    out = P.GEOS._geos_vdiff_native_target!(strategy, ws, raw)

    # Exact answer: the area-weighted mean of the fine Cartesian vectors
    # Ω × x_f is Ω × x̄, projected on the coarse-centre east/north axes.
    coarse_mesh = grid.mesh
    area = fine_mesh.cell_areas
    max_err = 0.0; max_err_polar = 0.0; max_scalar_err = 0.0
    for p in 1:6
        flon, flat = G.panel_cell_center_lonlat(fine_mesh, p)
        clon, clat = G.panel_cell_center_lonlat(coarse_mesh, p)
        for j in 1:Ndst, i in 1:Ndst
            xbar = (0.0, 0.0, 0.0); A = 0.0
            for jj in 1:2, ii in 1:2
                fi, fj = 2(i - 1) + ii, 2(j - 1) + jj
                λ, φ = deg2rad(flon[fi, fj]), deg2rad(flat[fi, fj])
                a = area[fi, fj]
                xbar = xbar .+ a .* (cos(φ) * cos(λ), cos(φ) * sin(λ), sin(φ))
                A += a
            end
            Vbar = G.cross3(Ω, xbar ./ A)
            e, n = en(deg2rad(clon[i, j]), deg2rad(clat[i, j]))
            for k in 1:Nz
                err = hypot(out.u[p][i, j, k] - k * G.dot3(Vbar, e),
                            out.v[p][i, j, k] - k * G.dot3(Vbar, n))
                max_err = max(max_err, err)
                abs(clat[i, j]) > 60 && (max_err_polar = max(max_err_polar, err))
            end
        end
        ref_t = AtmosTransport.Regridding.coarsen_area_weighted!(zeros(Ndst, Ndst, Nz), t[p], area, 2)
        ref_q = AtmosTransport.Regridding.coarsen_area_weighted!(zeros(Ndst, Ndst, Nz), qv[p], area, 2)
        max_scalar_err = max(max_scalar_err, maximum(abs, out.t[p] .- ref_t),
                             maximum(abs, out.qv[p] .- ref_q))
    end
    @test max_err < 1e-12          # vector mean: exact up to round-off
    @test max_err_polar < 1e-12    # including the polar-panel cells
    @test max_scalar_err == 0      # T, QV: unchanged plain area means

    # The component mean that the vector mean replaces is O(1 m/s) wrong
    # near the poles for this flow (the regression this test guards).
    comp_err = maximum(1:6) do p
        cu = AtmosTransport.Regridding.coarsen_area_weighted!(zeros(Ndst, Ndst, Nz), fine[p][1], area, 2)
        maximum(abs, cu .- out.u[p])
    end
    @test comp_err > 0.1

    # Float32 panels, as in production: same answer to Float32 rounding
    # (|V| up to ~16 m/s at level 2, eps(16f0) ≈ 1.9e-6).
    ws32 = P.GEOS._geos_strategy_workspace(strategy, settings, grid, Float32, Nz, Nz)
    raw32 = (vdiff = map(f -> map(x -> Float32.(x), f), raw.vdiff),)
    out32 = P.GEOS._geos_vdiff_native_target!(strategy, ws32, raw32)
    @test maximum(p -> maximum(abs, out32.u[p] .- out.u[p]), 1:6) < 3e-5
    @test maximum(p -> maximum(abs, out32.v[p] .- out.v[p]), 1:6) < 3e-5
end

@testset "GEOS block coarsening rejects a target cube not nested in the native one" begin
    P = AtmosTransport.Preprocessing
    settings = GEOSITSettings(root_dir = mktempdir(), Nc = 32, include_vdiff_fields = true)
    grid = build_target_geometry(
        Dict{String,Any}("type" => "cubed_sphere", "Nc" => 16, "panel_convention" => "geos_native",
                          "definition" => "equiangular_gnomonic"), Float64)
    strategy = P.GEOS._geos_cs_resolution_strategy(settings, grid)
    @test_throws ArgumentError P.GEOS._geos_strategy_workspace(strategy, settings, grid, Float64, 2, 2)
    nested = build_target_geometry(
        Dict{String,Any}("type" => "cubed_sphere", "Nc" => 16, "panel_convention" => "geos_native"), Float64)
    @test P.GEOS._geos_strategy_workspace(strategy, settings, nested, Float64, 2, 2) !== nothing
end

@testset "GEOS native binaries without the current mass-flux convention are rejected on load" begin
    # The on-disk names are pinned here as literals.
    MD = AtmosTransport.MetDrivers
    vc = HybridSigmaPressure([0.0, 1000, 2000], [0.0, 0.2, 1.0])
    function write_fixture(path, extra_header)
        Nc, Nz = 2, 2
        window = (m = ntuple(_ -> fill(1e15, Nc, Nc, Nz), NPANEL),
                  am = ntuple(_ -> zeros(Nc + 1, Nc, Nz), NPANEL),
                  bm = ntuple(_ -> zeros(Nc, Nc + 1, Nz), NPANEL),
                  cm = ntuple(_ -> zeros(Nc, Nc, Nz + 1), NPANEL),
                  ps = ntuple(_ -> fill(95_000.0, Nc, Nc), NPANEL))
        writer = MD.open_streaming_cs_transport_binary(
            path, Nc, NPANEL, Nz, 1, vc; planet_radius = AtmosTransport.Parameters.EARTH_RADIUS,
            steps_per_window = 1, mass_basis = :dry,
            surface_pressure_basis = AtmosTransport.DrySurfacePressure(),
            extra_header = Dict{String, Any}(extra_header))
        MD.write_streaming_cs_window!(writer, window, Nc, NPANEL)
        MD.close_streaming_transport_binary!(writer)
        return path
    end
    open_error(path) = try
        close(TransportBinaryReader(path; FT = Float64)); nothing
    catch err
        err
    end
    marker = "geos_cs_resolution_strategy" => "identity"
    mktempdir() do dir
        cases = (
            ("current", [marker, "geos_mass_flux_convention" => "fv3_west_south_total_air_to_dry_v1"], nothing),
            ("not a GEOS native binary", Pair{String, Any}[], nothing),
            ("before the convention record", [marker], r"east/north faces.*Regenerate"s),
            ("unknown convention", [marker, "geos_mass_flux_convention" => "fv3_east_north_v0"],
             r"reads only \"fv3_west_south_total_air_to_dry_v1\""),
        )
        for (label, header, pattern) in cases
            err = open_error(write_fixture(joinpath(dir, replace(label, r"\W+" => "_") * ".bin"), header))
            if pattern === nothing
                @test err === nothing
            else
                @test err isa ArgumentError && occursin(pattern, sprint(showerror, err))
            end
        end
    end
end
