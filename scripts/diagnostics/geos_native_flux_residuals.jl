#!/usr/bin/env julia
#
# Column mass residual of GEOS-IT native mass fluxes before the column balance,
# by cell class, and the size of the balance correction, for four readings of
# MFXC/MFYC:
#
#   (a) east/north faces, total air   the reading before 2026-12-19 (re-created
#                                     here; production no longer has it)
#   (b) west/south faces, total air   FV3 staggering, no humidity factor
#   (c) west/south faces, dry, centered    production default
#   (d) west/south faces, dry, gchp_cell   GCHP's spatial face rule
#
# (b)-(d) run the production reader and staggering (`read_window!`,
# `geos_native_to_face_flux!`, `balance_cs_column_mass_fluxes!`). The residual
# of a cell is the change of its dry column mass over the window minus the
# column-integrated horizontal convergence of the window, in Pa/h, area-weighted
# RMS over interior cells, cells on one panel edge (west/south or east/north)
# and the 24 panel-corner cells. The balance correction is RMS(Δflux)/RMS(flux)
# over all faces, with max|Δflux|/RMS(flux). "Balance" is the column balance
# alone, without the global dry-mass pin that production runs after it, so it
# measures how far the archived fluxes are from closing each column.
#
# The cube size and level count come from the GEOS-IT source description
# (config/met_sources/geosit.toml) and its hybrid coefficients.
#
# Usage (from the repository root, reads the archive only):
#
#   julia --project=. scripts/diagnostics/geos_native_flux_residuals.jl \
#       <GEOS-IT root> <YYYY-MM-DD> <window> [<window> ...]
#
# where <GEOS-IT root> holds YYYYMMDD/GEOSIT.YYYYMMDD.{CTM_A1,CTM_I1}.C180.nc and
# the next day. See docs/resources/developer_notes/
# GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md for the results.

using AtmosTransport, Dates, Printf, Statistics
const P = AtmosTransport.Preprocessing
const PAR = AtmosTransport.Parameters
const G = P.GEOS
using AtmosTransport.Grids: CS_PANEL_COUNT, PanelConnectivity, EDGE_WEST, EDGE_SOUTH,
    reciprocal_edge, cs_edge_face_location, seam_mirror_sign

const FT = Float64
const SECONDS_PER_HOUR = 3600.0
const GRAVITY = FT(PAR.STANDARD_GRAVITY)
const MET_SOURCE = joinpath(pkgdir(AtmosTransport), "config", "met_sources", "geosit.toml")
const CELL_CLASSES = (:interior, :edge_ws, :edge_en, :corner, :all)

# (a): MFXC[i] on x face i + 1 and MFYC[j] on y face j + 1, each panel's
# west/south edge taken from the neighbour panel, as before 2026-12-19.
function east_north_faces!(am, bm, mfxc, mfyc, conn::PanelConnectivity, Nc, Nz, scale)
    for p in 1:CS_PANEL_COUNT, k in 1:Nz, j in 1:Nc, i in 1:Nc
        am[p][i + 1, j, k] = mfxc[p][i, j, k] * scale
        bm[p][i, j + 1, k] = mfyc[p][i, j, k] * scale
    end
    for p in 1:CS_PANEL_COUNT, e in (EDGE_WEST, EDGE_SOUTH)
        ne = conn.neighbors[p][e]
        eq = reciprocal_edge(conn, p, e)
        mirror = seam_mirror_sign(e, eq, FT)
        for s in 1:Nc
            t = ne.orientation == 0 ? s : Nc + 1 - s
            src_dir, si, sj = cs_edge_face_location(eq, t, Nc)
            dst_dir, di, dj = cs_edge_face_location(e, s, Nc)
            src = src_dir == 1 ? am[ne.panel] : bm[ne.panel]
            dst = dst_dir == 1 ? am[p] : bm[p]
            for k in 1:Nz
                dst[di, dj, k] = mirror * src[si, sj, k]
            end
        end
    end
    return nothing
end

west_south_faces!(am, bm, mfxc, mfyc, conn, Nc, Nz, scale) =
    P.geos_native_to_face_flux!(am, bm, mfxc, mfyc, conn, Nc, Nz, scale)

# Dry column-mass change minus 2·steps × column convergence [kg per window].
function column_residual(am, bm, m0, m1, steps, Nc, Nz)
    r = ntuple(_ -> zeros(FT, Nc, Nc), CS_PANEL_COUNT)
    for p in 1:CS_PANEL_COUNT, j in 1:Nc, i in 1:Nc
        convergence = zero(FT); dm = zero(FT)
        for k in 1:Nz
            convergence += am[p][i, j, k] - am[p][i + 1, j, k] + bm[p][i, j, k] - bm[p][i, j + 1, k]
            dm += m1[p][i, j, k] - m0[p][i, j, k]
        end
        r[p][i, j] = dm - 2 * steps * convergence
    end
    return r
end

function cell_class(i, j, Nc)
    west, east, south, north = i == 1, i == Nc, j == 1, j == Nc
    edges = west + east + south + north
    edges == 0 && return :interior
    edges >= 2 && return :corner
    return (west || south) ? :edge_ws : :edge_en
end

# Area-weighted RMS and max |·| of the residual per class [Pa/h]; the window is
# one hour long.
function class_statistics(r, area, Nc, window_hours)
    acc = Dict(c => zeros(3) for c in CELL_CLASSES)
    for p in 1:CS_PANEL_COUNT, j in 1:Nc, i in 1:Nc
        pa_per_hour = r[p][i, j] * GRAVITY / area[i, j] / window_hours
        for c in (cell_class(i, j, Nc), :all)
            a = acc[c]
            a[1] += area[i, j] * pa_per_hour^2
            a[2] += area[i, j]
            a[3] = max(a[3], abs(pa_per_hour))
        end
    end
    return Dict(c => (rms = sqrt(v[1] / v[2]), max = v[3]) for (c, v) in acc)
end

# GEOS-IT settings from the source description; a relative coefficients path is
# taken from the repository root so the script runs from any directory.
function source_settings(root, face_humidity)
    settings = P.load_met_settings(MET_SOURCE; root_dir = root, flux_face_humidity = face_humidity)
    isabspath(settings.coefficients_file) && return settings
    return P.load_met_settings(MET_SOURCE; root_dir = root, flux_face_humidity = face_humidity,
        coefficients_file = joinpath(pkgdir(AtmosTransport), settings.coefficients_file))
end

rms(x) = sqrt(mean(abs2, x))
flat(am, bm) = vcat([vec(a) for a in am]..., [vec(b) for b in bm]...)

function main(args)
    length(args) >= 3 || error("usage: geos_native_flux_residuals.jl <GEOS-IT root> <YYYY-MM-DD> <window>...")
    root, date, windows = args[1], Date(args[2]), parse.(Int, args[3:end])
    centered = source_settings(root, P.CenteredFaceHumidity())
    gchp = source_settings(root, P.GCHPCellFaceHumidity())
    handles = G.open_geos_day(centered, date)
    Nc, Nz = centered.Nc, AtmosTransport.Grids.n_levels(handles.vc)
    grid = P.build_target_geometry(Dict{String, Any}("type" => "cubed_sphere", "Nc" => Nc,
        "panel_convention" => "geos_native", "definition" => "gmao_equal_distance"), FT)
    area, conn = grid.mesh.cell_areas, grid.mesh.connectivity
    steps = round(Int, PAR.GEOS_MET_INTERVAL_SECONDS / centered.mass_flux_dt)
    scale = FT(centered.mass_flux_dt / 2) / GRAVITY
    window_hours = PAR.GEOS_MET_INTERVAL_SECONDS / SECONDS_PER_HOUR
    weights = P.column_weights(:hybrid_mass, handles.vc.B)
    @printf("GEOS-IT C%d %s, level orientation %s, %d steps per window\n",
            Nc, date, handles.orientation, steps)
    try
        for win in windows
            raw_c = G.allocate_raw_window(centered; FT, Nz)
            G.read_window!(raw_c, centered, handles, date, win)
            raw_g = G.allocate_raw_window(gchp; FT, Nz)
            G.read_window!(raw_g, gchp, handles, date, win)
            # The archived total-air fluxes, per second as `read_window!` scales them.
            inv_dt = inv(FT(centered.mass_flux_dt))
            total_x = map(a -> a .* inv_dt, G._read_panels_3d(handles.ctm_a1, "MFXC", win, handles.orientation; FT))
            total_y = map(a -> a .* inv_dt, G._read_panels_3d(handles.ctm_a1, "MFYC", win, handles.orientation; FT))
            m0 = ntuple(p -> raw_c.m[p] .* area ./ GRAVITY, CS_PANEL_COUNT)
            m1 = ntuple(p -> raw_c.m_next[p] .* area ./ GRAVITY, CS_PANEL_COUNT)
            println("\nwindow $win: residual RMS [Pa/h] all | interior | edge W/S | edge E/N | corner (max all, corner); balance RMS(Δ)/RMS(F) [max|Δ|/RMS(F)]")
            cases = (("(a) east/north, total", east_north_faces!, total_x, total_y),
                     ("(b) west/south, total", west_south_faces!, total_x, total_y),
                     ("(c) west/south, centered", west_south_faces!, raw_c.am, raw_c.bm),
                     ("(d) west/south, gchp_cell", west_south_faces!, raw_g.am, raw_g.bm))
            for (name, stagger!, mfxc, mfyc) in cases
                am = ntuple(_ -> zeros(FT, Nc + 1, Nc, Nz), CS_PANEL_COUNT)
                bm = ntuple(_ -> zeros(FT, Nc, Nc + 1, Nz), CS_PANEL_COUNT)
                stagger!(am, bm, mfxc, mfyc, conn, Nc, Nz, scale)
                st = class_statistics(column_residual(am, bm, m0, m1, steps, Nc, Nz), area, Nc, window_hours)
                before = flat(am, bm)
                P.balance_cs_column_mass_fluxes!(am, bm, m0, m1, grid.face_table, grid.cell_degree, steps,
                                                 grid.poisson_scratch; weights)
                delta = flat(am, bm) .- before
                @printf("%-27s %7.1f | %7.1f | %7.1f | %7.1f | %7.1f  (%.0f, %.0f);  %.4f [%.3f]\n",
                        name, st[:all].rms, st[:interior].rms, st[:edge_ws].rms, st[:edge_en].rms,
                        st[:corner].rms, st[:all].max, st[:corner].max,
                        rms(delta) / rms(before), maximum(abs, delta) / rms(before))
            end
        end
    finally
        G.close_geos_day!(handles)
    end
    return nothing
end

main(ARGS)
