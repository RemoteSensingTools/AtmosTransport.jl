# Per panel-edge column residual of GEOS native MFXC/MFYC (total air, before any
# balance) for the reading before 2026-12-19, (a) east/north faces, and the FV3
# reading, (b) west/south faces (the production `geos_native_to_face_flux!`).
# GEOS-IT C180 or GEOS-FP C720; prints the interior RMS and, per panel edge, the
# RMS over cells 2..Nc-1 of the edge row, plus |r| at the four corner cells [Pa/h].
# The first line compares the production dry fluxes with the total-air fluxes.
#
#   julia --project=. scripts/diagnostics/heritage/geos_flux_2026_seam_check.jl \
#       it|fp <archive root> <YYYY-MM-DD> <window>
using AtmosTransport, Dates, Printf, Statistics
const P = AtmosTransport.Preprocessing
const G = P.GEOS
using AtmosTransport.Grids: CS_PANEL_COUNT, PanelConnectivity, EDGE_WEST, EDGE_SOUTH, reciprocal_edge,
    cs_edge_face_location, seam_mirror_sign
const FT = Float64
const g = FT(P.STANDARD_GRAVITY)
const MET_SOURCES = Dict("it" => "geosit.toml", "fp" => "geosfp.toml")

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

function residuals(am, bm, m0, m1, A, Nc, Nz, steps)
    r = ntuple(_ -> zeros(Float64, Nc, Nc), CS_PANEL_COUNT)
    for p in 1:CS_PANEL_COUNT, j in 1:Nc, i in 1:Nc
        c = 0.0; dm = 0.0
        for k in 1:Nz
            c += am[p][i, j, k] - am[p][i+1, j, k] + bm[p][i, j, k] - bm[p][i, j+1, k]
            dm += m1[p][i, j, k] - m0[p][i, j, k]
        end
        r[p][i, j] = (dm - 2 * steps * c) * g / A[i, j]
    end
    return r
end

total_flux(handles, ::G.GEOSITSettings, name, win, FT) =
    G._read_panels_3d(handles.ctm_a1, name, win, handles.orientation; FT)
total_flux(handles, ::G.GEOSFPSettings, name, win, FT) =
    G._read_panels_3d(handles.ctm[win], name, 1, handles.orientation; FT)

function main(args)
    which, root, date, win = args[1], args[2], Date(args[3]), parse(Int, args[4])
    met_source = joinpath(pkgdir(AtmosTransport), "config", "met_sources", MET_SOURCES[which])
    coefficients = joinpath(pkgdir(AtmosTransport), "config", "geos_L72_coefficients.toml")
    settings = P.load_met_settings(met_source; root_dir = root, coefficients_file = coefficients)
    handles = P.open_day(settings, date; next_day_handle = true)
    Nc = settings.Nc; Nz = AtmosTransport.Grids.n_levels(handles.vc)
    mesh = G.source_grid(settings; FT)
    A = mesh.cell_areas; conn = mesh.connectivity
    raw = G.allocate_raw_window(settings; FT, Nz)
    G.read_window!(raw, settings, handles, date, win)
    inv_dt = inv(FT(settings.mass_flux_dt))
    tx = map(a -> a .* inv_dt, total_flux(handles, settings, "MFXC", win, FT))
    ty = map(a -> a .* inv_dt, total_flux(handles, settings, "MFYC", win, FT))
    # dry/total factor, regression through origin over all faces
    num = sum(sum(raw.am[p] .* tx[p]) + sum(raw.bm[p] .* ty[p]) for p in 1:CS_PANEL_COUNT)
    den = sum(sum(abs2, tx[p]) + sum(abs2, ty[p]) for p in 1:CS_PANEL_COUNT)
    @printf("%s C%d window %d: dry/total flux regression factor %.5f, 1 - global mean q %.5f\n",
            which, Nc, win, num / den,
            1 - mean(mean(0.5 .* (raw.qv[p] .+ raw.qv_next[p])) for p in 1:CS_PANEL_COUNT))
    flush(stdout)
    steps = round(Int, AtmosTransport.Parameters.GEOS_MET_INTERVAL_SECONDS / settings.mass_flux_dt)
    scale = FT(settings.mass_flux_dt / 2) / g
    m0 = ntuple(p -> raw.m[p] .* A ./ g, CS_PANEL_COUNT)
    m1 = ntuple(p -> raw.m_next[p] .* A ./ g, CS_PANEL_COUNT)
    edgename = ("N", "S", "E", "W")
    for (name, f!) in (("(a) E/N total", east_north_faces!), ("(b) W/S total", P.geos_native_to_face_flux!))
        am = ntuple(_ -> zeros(FT, Nc + 1, Nc, Nz), CS_PANEL_COUNT)
        bm = ntuple(_ -> zeros(FT, Nc, Nc + 1, Nz), CS_PANEL_COUNT)
        f!(am, bm, tx, ty, conn, Nc, Nz, scale)
        r = residuals(am, bm, m0, m1, A, Nc, Nz, steps)
        interior = sqrt(mean(abs2, vcat([vec(r[p][3:Nc-2, 3:Nc-2]) for p in 1:CS_PANEL_COUNT]...)))
        @printf("%s: interior RMS %.1f Pa/h; per panel edge RMS (cells 2..Nc-1 of the edge row):\n", name, interior)
        for p in 1:CS_PANEL_COUNT
            vals = String[]
            for e in 1:4
                cells = e == 1 ? [r[p][i, Nc] for i in 2:Nc-1] : e == 2 ? [r[p][i, 1] for i in 2:Nc-1] :
                        e == 3 ? [r[p][Nc, j] for j in 2:Nc-1] : [r[p][1, j] for j in 2:Nc-1]
                push!(vals, @sprintf("%s->P%d %7.1f", edgename[e], conn.neighbors[p][e].panel, sqrt(mean(abs2, cells))))
            end
            corners = [r[p][1, 1], r[p][Nc, 1], r[p][1, Nc], r[p][Nc, Nc]]
            @printf("   P%d  %s | corners |r| %s\n", p, join(vals, "  "), join([@sprintf("%.0f", abs(c)) for c in corners], " "))
            flush(stdout)
        end
    end
    P.close_day!(handles)
    return nothing
end

main(ARGS)
