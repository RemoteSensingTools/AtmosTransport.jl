# A/B comparison of two GEOS-IT C180 native transport binaries of the same day
# (e.g. base vs flux-convention fix), plus each binary against GEOS's archived
# OMEGA at the interfaces.
#
#   GEOS_RAW_ROOT=<GEOS-IT C180 archive> julia -t8 --project=. \
#       scripts/diagnostics/heritage/geos_flux_2026_compare_binaries.jl \
#       <binA> <binB> <YYYY-MM-DD> <out_prefix> [labelA labelB]
#
# Writes <out_prefix>.nc (all per-window, per-level arrays) and <out_prefix>.txt
# (tables). Units: binary am/bm/cm/m are full-window amounts [kg per 1-h window].
# All per-level statistics are given per level and aggregated over bands (see
# BANDS below; level k = 1 is TOA, cm[k] is the top interface of layer k,
# positive downward).
#
# Per window w, level k, for each binary X in (A, B):
#   hflux_rms_X      RMS over all faces of am and bm                         [kg]
#   cm_rms_X         RMS of cm at interface k (k = 1..Nz+1)                   [kg]
#   cm_rough_X       RMS(cm - 3x3 cell mean of cm), panel interior            [kg]
#   divh_rms_X       RMS of the outflow divergence am[i+1]-am[i]+bm[j+1]-bm[j] [kg]
#   vdiv_rough_X     r_vdiv per level: RMS(5-pt Laplacian of cm[k]-cm[k+1]) / std, SH (lat<-30)
#                    panel interior  (the binary-level fingering metric of
#                    scripts/diagnostics/heritage/fingerfix_proto_cm-hyperdiffusion-via-potential.jl)
#   cont_resid_X     max |m(w+1) - m(w) + divh + cm[k+1]-cm[k]| / m(w)  (replay check, w < nwin)
# Differences B - A: hflux_diff_rms/max, cm_diff_rms/max, divh_diff_rms, m_diff_max.
# OMEGA (A3dyn, 3-h means stamped 01:30, 04:30, ...): for record r the binary cm
# is summed over windows 3r-2..3r and compared with
#   cm_omega = OMEGA_ifc * (1 - qv_ifc) * area / g * 10800 s
# (interface value = mean of the adjacent layers, qv from the binary's vdiff_qv
# window-start humidity averaged over the three windows; sign: cm and OMEGA both
# positive downward, the convention of src/Preprocessing/Sources/GEOS/geos_cs_omega.jl).
# Only interfaces with B = 0 are like-for-like: there the coordinate surface is
# a fixed pressure, so the vertical mass flux through it is omega * A / g exactly
# in the continuous equations; at hybrid interfaces cm = (omega - B dps/dt -
# v.grad p) A / g and differs from omega by construction.
# Caveat: averaging the layer OMEGA to interfaces, as done here, compares cm with
# a 1-2-1 vertically filtered copy of itself and understates the agreement; use
# geos_flux_2026_omega_method_check.py (layer mid-points) for that comparison.
# The flux differences and r_vdiv of this script are not affected.
using AtmosTransport, Dates, Printf, Statistics, NCDatasets
using AtmosTransport.MetDrivers: TransportBinaryReader, load_window!, window_count, mesh_definition
using AtmosTransport.Grids: CubedSphereMesh, panel_cell_center_lonlat
const P = AtmosTransport.Preprocessing

binA, binB, datestr, outp = ARGS[1:4]
labA = length(ARGS) >= 5 ? ARGS[5] : "A"; labB = length(ARGS) >= 6 ? ARGS[6] : "B"
const RAW = get(ENV, "GEOS_RAW_ROOT") do
    error("set GEOS_RAW_ROOT to the GEOS-IT C180 archive (YYYYMMDD/GEOSIT.YYYYMMDD.A3dyn.C180.nc)")
end
date = Date(datestr)
rA = TransportBinaryReader(binA; FT = Float64); rB = TransportBinaryReader(binB; FT = Float64)
hA = rA.header; hB = rB.header
const Nc = hA.geometry.Nc; const Nz = hA.nlevel; const nw = hA.nwindow
(hB.geometry.Nc, hB.nlevel, hB.nwindow) == (Nc, Nz, nw) || error("binaries differ in shape")
hA.flux_kind == hB.flux_kind || error("flux kinds differ: $(hA.flux_kind) vs $(hB.flux_kind)")
Ai = hA.A_ifc; Bi = hA.B_ifc
mesh = CubedSphereMesh(; FT = Float64, Nc = Nc, Hp = 0, definition = mesh_definition(rA))
const lats = ntuple(p -> Float64.(panel_cell_center_lonlat(mesh, p)[2]), 6)
const area = Float64.(mesh.cell_areas)
const g = Float64(P.STANDARD_GRAVITY)

# ---- levels and bands --------------------------------------------------------
psref = 1.0e5
pmid = [0.5 * (Ai[k] + Ai[k+1] + (Bi[k] + Bi[k+1]) * psref) / 100 for k in 1:Nz]       # hPa
pifc = [(Ai[k] + Bi[k] * psref) / 100 for k in 1:Nz+1]
dB = [Bi[k+1] - Bi[k] for k in 1:Nz]
const PURE_DB = 1e-6        # the repo's hybrid/pure rule (column_weights, docs/src/preprocessing/geos_native_cs.md)
BANDS = [
    ("pure_pressure(dB<1e-6)", findall(<(PURE_DB), dB)),
    ("strat_above_UTLS(p<80)", findall(p -> p < 80, pmid)),
    ("UTLS(80-300hPa)",        findall(p -> 80 <= p <= 300, pmid)),
    ("troposphere(p>300)",     findall(p -> p > 300, pmid)),
    ("all",                    collect(1:Nz)),
]
IFC_BANDS = [   # interface bands for cm: by interface pressure, interior interfaces only
    ("pure_pressure_ifc(B=0)", findall(k -> 1 < k <= Nz && Bi[k] == 0, 1:Nz+1)),
    ("strat_above_UTLS(p<80)", findall(k -> 1 < k <= Nz && pifc[k] < 80, 1:Nz+1)),
    ("UTLS(80-300hPa)",        findall(k -> 1 < k <= Nz && 80 <= pifc[k] <= 300, 1:Nz+1)),
    ("troposphere(p>300)",     findall(k -> 1 < k <= Nz && pifc[k] > 300, 1:Nz+1)),
    ("all_interior",           collect(2:Nz)),
]
utls = findall(p -> 80 <= p <= 300, pmid)

# ---- helpers ---------------------------------------------------------------
rms(x) = isempty(x) ? NaN : sqrt(mean(abs2, x))
faces(am, bm, k) = vcat([vec(am[p][:, :, k]) for p in 1:6]..., [vec(bm[p][:, :, k]) for p in 1:6]...)
divh(am, bm, p, i, j, k) = am[p][i+1, j, k] - am[p][i, j, k] + bm[p][i, j+1, k] - bm[p][i, j, k]
function divh_level(am, bm, k)
    out = Vector{Float64}(undef, 6 * Nc * Nc); n = 0
    for p in 1:6, j in 1:Nc, i in 1:Nc; n += 1; out[n] = divh(am, bm, p, i, j, k); end
    out
end
function rough3(f, p, k)          # f[p][i,j,k] minus its 3x3 mean, panel interior
    s = 0.0; n = 0
    @inbounds for j in 2:Nc-1, i in 2:Nc-1
        m9 = 0.0
        for jj in j-1:j+1, ii in i-1:i+1; m9 += f[p][ii, jj, k]; end
        s += (f[p][i, j, k] - m9 / 9)^2; n += 1
    end
    s, n
end
rough3_level(f, k) = (t = [rough3(f, p, k) for p in 1:6]; sqrt(sum(first, t) / sum(last, t)))
function rvdiv_level(cm, k)       # SH normalized 5-pt Laplacian roughness of cm[k]-cm[k+1]
    lap = Float64[]; vals = Float64[]
    for p in 1:6, j in 2:Nc-1, i in 2:Nc-1
        lats[p][i, j] < -30 || continue
        v(ii, jj) = cm[p][ii, jj, k] - cm[p][ii, jj, k+1]
        push!(lap, v(i, j) - 0.25 * (v(i+1, j) + v(i-1, j) + v(i, j+1) + v(i, j-1))); push!(vals, v(i, j))
    end
    sd = std(vals); sd > 0 ? sqrt(mean(abs2, lap)) / sd : NaN
end
corr(a, b) = (a = vec(a); b = vec(b); cor(a, b))

function cont_resid!(out, w, prev, d)
    for k in 1:Nz
        r = 0.0
        @inbounds for p in 1:6, j in 1:Nc, i in 1:Nc
            res = d.m[p][i, j, k] - prev.m[p][i, j, k] + divh(prev.am, prev.bm, p, i, j, k) +
                  prev.cm[p][i, j, k+1] - prev.cm[p][i, j, k]
            r = max(r, abs(res) / prev.m[p][i, j, k])
        end
        out[w, k] = r
    end
end
function omega_cm(om, qsum, has_qv)
    cmo = ntuple(_ -> zeros(Nc, Nc, Nz + 1), 6)
    @inbounds for p in 1:6, k in 2:Nz, j in 1:Nc, i in 1:Nc
        q = has_qv ? 0.5 * (qsum[p][i, j, k-1] + qsum[p][i, j, k]) / 3 : 0.0
        cmo[p][i, j, k] = 0.5 * (om[p][i, j, k-1] + om[p][i, j, k]) * (1 - q) * area[i, j] / g * 10800
    end
    cmo
end

function main()
# ---- per window / per level -------------------------------------------------
Z(n...) = fill(NaN, n...)
V = Dict{String, Array{Float64}}()
for X in ("A", "B")
    for n in ("hflux_rms", "divh_rms", "vdiv_rough", "cont_resid"); V["$(n)_$X"] = Z(nw, Nz); end
    for n in ("cm_rms", "cm_rough"); V["$(n)_$X"] = Z(nw, Nz + 1); end
end
for n in ("hflux_diff_rms", "hflux_diff_max", "divh_diff_rms", "m_diff_max"); V[n] = Z(nw, Nz); end
for n in ("cm_diff_rms", "cm_diff_max"); V[n] = Z(nw, Nz + 1); end
# 3-hourly OMEGA comparison: per record, per interface
nrec = nw ÷ 3
for X in ("A", "B"), n in ("om_cm_rms", "om_corr", "om_diffrms", "om_bin_rough")
    V["$(n)_$X"] = Z(nrec, Nz + 1)
end
V["om_rms"] = Z(nrec, Nz + 1); V["om_rough"] = Z(nrec, Nz + 1)

cmsum = Dict(X => ntuple(_ -> zeros(Nc, Nc, Nz + 1), 6) for X in ("A", "B"))
qsum = ntuple(_ -> zeros(Nc, Nc, Nz), 6)
has_qv = :vdiff_qv in hA.payload_sections
ctm = NCDataset(joinpath(RAW, Dates.format(date, "yyyymmdd"), "GEOSIT.$(Dates.format(date, "yyyymmdd")).CTM_A1.C180.nc"))
orient = P.GEOS.detect_level_orientation(ctm); close(ctm)
a3 = NCDataset(joinpath(RAW, Dates.format(date, "yyyymmdd"), "GEOSIT.$(Dates.format(date, "yyyymmdd")).A3dyn.C180.nc"))
a3times = string.(a3["time"][:])

prevA = nothing; prevB = nothing
for w in 1:nw
    wa = load_window!(rA, w); wb = load_window!(rB, w)
    for (X, d) in (("A", wa), ("B", wb))
        for k in 1:Nz
            V["hflux_rms_$X"][w, k] = rms(faces(d.am, d.bm, k))
            V["divh_rms_$X"][w, k] = rms(divh_level(d.am, d.bm, k))
            V["vdiv_rough_$X"][w, k] = rvdiv_level(d.cm, k)
        end
        for k in 1:Nz+1
            V["cm_rms_$X"][w, k] = rms(vcat([vec(d.cm[p][:, :, k]) for p in 1:6]...))
            V["cm_rough_$X"][w, k] = rough3_level(d.cm, k)
        end
        for p in 1:6; cmsum[X][p] .+= d.cm[p]; end
    end
    if has_qv
        for p in 1:6; qsum[p] .+= wa.vdiff.qv[p]; end
    end
    for k in 1:Nz
        df = faces(wb.am, wb.bm, k) .- faces(wa.am, wa.bm, k)
        V["hflux_diff_rms"][w, k] = rms(df); V["hflux_diff_max"][w, k] = maximum(abs, df)
        V["divh_diff_rms"][w, k] = rms(divh_level(wb.am, wb.bm, k) .- divh_level(wa.am, wa.bm, k))
        V["m_diff_max"][w, k] = maximum(p -> maximum(abs, wb.m[p][:, :, k] .- wa.m[p][:, :, k]), 1:6)
    end
    for k in 1:Nz+1
        dc = vcat([vec(wb.cm[p][:, :, k] .- wa.cm[p][:, :, k]) for p in 1:6]...)
        V["cm_diff_rms"][w, k] = rms(dc); V["cm_diff_max"][w, k] = maximum(abs, dc)
    end
    # replay/continuity check of window w-1 against this window's start mass
    prevA === nothing || cont_resid!(V["cont_resid_A"], w - 1, prevA, wa)
    prevB === nothing || cont_resid!(V["cont_resid_B"], w - 1, prevB, wb)
    prevA = (m = wa.m, am = wa.am, bm = wa.bm, cm = wa.cm)
    prevB = (m = wb.m, am = wb.am, bm = wb.bm, cm = wb.cm)
    if w % 3 == 0                                   # close a 3-hour OMEGA record
        r = w ÷ 3
        om = P.GEOS._read_panels_3d(a3["OMEGA"], r, orient; FT = Float64)
        cmo = omega_cm(om, qsum, has_qv)
        for k in 1:Nz+1
            o = vcat([vec(cmo[p][:, :, k]) for p in 1:6]...)
            V["om_rms"][r, k] = rms(o); V["om_rough"][r, k] = rough3_level(cmo, k)
            for X in ("A", "B")
                c = vcat([vec(cmsum[X][p][:, :, k]) for p in 1:6]...)
                V["om_cm_rms_$X"][r, k] = rms(c)
                V["om_corr_$X"][r, k] = (rms(c) > 0 && rms(o) > 0) ? corr(c, o) : NaN
                V["om_diffrms_$X"][r, k] = rms(c .- o)
                V["om_bin_rough_$X"][r, k] = rough3_level(cmsum[X], k)
            end
        end
        for X in ("A", "B"), p in 1:6; fill!(cmsum[X][p], 0); end
        for p in 1:6; fill!(qsum[p], 0); end
    end
    @printf("window %2d done\n", w); flush(stdout)
end
close(a3)

# ---- output ------------------------------------------------------------------
isfile(outp * ".nc") && rm(outp * ".nc")
NCDataset(outp * ".nc", "c") do ds
    ds.attrib["binA"] = binA; ds.attrib["binB"] = binB; ds.attrib["labelA"] = labA; ds.attrib["labelB"] = labB
    ds.attrib["date"] = datestr; ds.attrib["units"] = "kg per 1-h window (full-window amounts); vdiv_rough, om_corr dimensionless"
    ds.attrib["omega_times"] = join(a3times, ",")
    ds.attrib["stepsA"] = join(hA.steps_per_window_by_window, ","); ds.attrib["stepsB"] = join(hB.steps_per_window_by_window, ",")
    defDim(ds, "window", nw); defDim(ds, "level", Nz); defDim(ds, "interface", Nz + 1); defDim(ds, "record3h", nrec)
    defVar(ds, "pmid_hPa_ps1000", pmid, ("level",)); defVar(ds, "pifc_hPa_ps1000", pifc, ("interface",))
    defVar(ds, "B_ifc", collect(Bi), ("interface",)); defVar(ds, "A_ifc", collect(Ai), ("interface",))
    for (n, a) in V
        dims = size(a, 1) == nrec && startswith(n, "om_") ? ("record3h",) : ("window",)
        dims = (dims..., size(a, 2) == Nz ? "level" : "interface")
        defVar(ds, n, permutedims(a), reverse(dims))   # stored (level|interface, window|record)
    end
end

open(outp * ".txt", "w") do io
    pr(args...) = (print(io, args...); print(args...))
    pr(@sprintf("A = %s  (%s)\nB = %s  (%s)\ndate %s, C%d, Nz=%d, %d windows, flux_kind=%s\n", labA, binA, labB, binB,
                datestr, Nc, Nz, nw, hA.flux_kind))
    pr("steps A: ", join(hA.steps_per_window_by_window, " "), "\nsteps B: ", join(hB.steps_per_window_by_window, " "), "\n")
    pr("OMEGA records (A3dyn time, minutes since 01:30): ", join(a3times, " "), "  qv for dry factor: ", has_qv ? "binary vdiff_qv" : "none (q=0)", "\n")
    pr("\nBands (layers, k=1 TOA; p at ps=1000 hPa):\n")
    for (b, ks) in BANDS
        pr(@sprintf("  %-26s k=%s  pmid %.2f..%.2f hPa\n", b, isempty(ks) ? "-" : "$(first(ks))..$(last(ks))",
                    pmid[first(ks)], pmid[last(ks)]))
    end
    for (b, ks) in IFC_BANDS
        pr(@sprintf("  ifc %-22s cm index %s  p %.2f..%.2f hPa\n", b, "$(first(ks))..$(last(ks))", pifc[first(ks)], pifc[last(ks)]))
    end
    dmean(a) = vec(mean(a; dims = 1))                         # day mean per level
    dmax(a) = vec(maximum(x -> isnan(x) ? -Inf : x, a; dims = 1))
    bandagg(v, ks; f = rms) = f(v[ks])
    lvl_cols = [("hflux_rms_A", dmean), ("hflux_rms_B", dmean), ("hflux_diff_rms", dmean), ("hflux_diff_max", dmax),
                ("divh_rms_A", dmean), ("divh_rms_B", dmean), ("divh_diff_rms", dmean),
                ("vdiv_rough_A", dmean), ("vdiv_rough_B", dmean), ("m_diff_max", dmax),
                ("cont_resid_A", dmax), ("cont_resid_B", dmax)]
    ifc_cols = [("cm_rms_A", dmean), ("cm_rms_B", dmean), ("cm_diff_rms", dmean), ("cm_diff_max", dmax),
                ("cm_rough_A", dmean), ("cm_rough_B", dmean), ("om_rms", dmean), ("om_rough", dmean),
                ("om_cm_rms_A", dmean), ("om_corr_A", dmean), ("om_diffrms_A", dmean), ("om_bin_rough_A", dmean),
                ("om_cm_rms_B", dmean), ("om_corr_B", dmean), ("om_diffrms_B", dmean), ("om_bin_rough_B", dmean)]
    pr("\n== Per layer (day mean over windows; *_max and cont_resid: day max). vdiv_rough = SH r_vdiv ==\n")
    pr(@sprintf("%3s %9s %4s", "k", "pmid", "dB=0"), join([@sprintf(" %14s", c) for (c, _) in lvl_cols]), "\n")
    L = Dict(c => f(V[c]) for (c, f) in lvl_cols)
    for k in 1:Nz
        pr(@sprintf("%3d %9.3f %4s", k, pmid[k], dB[k] < PURE_DB ? "yes" : ""), join([@sprintf(" %14.6e", L[c][k]) for (c, _) in lvl_cols]), "\n")
    end
    pr("\n-- band aggregates of the per-layer day means (RMS over layers in band; vdiv_rough: mean; *_max: max) --\n")
    for (b, ks) in BANDS
        pr(@sprintf("%-26s", b), join([@sprintf(" %s=%.4e", c, (endswith(c, "max") || startswith(c, "cont")) ? maximum(L[c][ks]) :
                                       startswith(c, "vdiv") ? mean(filter(!isnan, L[c][ks])) : rms(L[c][ks])) for (c, _) in lvl_cols]), "\n")
    end
    pr("\n== Per interface (cm; om_* are 3-h sums vs OMEGA, day mean over the 8 records) ==\n")
    pr(@sprintf("%3s %9s %4s", "k", "p_ifc", "B=0"), join([@sprintf(" %14s", c) for (c, _) in ifc_cols]), "\n")
    I = Dict(c => f(V[c]) for (c, f) in ifc_cols)
    for k in 1:Nz+1
        pr(@sprintf("%3d %9.3f %4s", k, pifc[k], Bi[k] == 0 ? "yes" : ""), join([@sprintf(" %14.6e", I[c][k]) for (c, _) in ifc_cols]), "\n")
    end
    pr("\n-- interface band aggregates (RMS over interfaces; corr: mean; *_max: max) --\n")
    for (b, ks) in IFC_BANDS
        pr(@sprintf("%-26s", b), join([@sprintf(" %s=%.4e", c, endswith(c, "max") ? maximum(I[c][ks]) :
                                       occursin("corr", c) ? mean(filter(!isnan, I[c][ks])) : rms(I[c][ks])) for (c, _) in ifc_cols]), "\n")
    end
    pr("\n-- r_vdiv (SH, UTLS 80-300 hPa mean over levels) per window: A | B --\n")
    for w in 1:nw
        pr(@sprintf("w%02d  %.4f | %.4f\n", w, mean(V["vdiv_rough_A"][w, utls]), mean(V["vdiv_rough_B"][w, utls])))
    end
    pr("\n-- header records (A | B) --\n")
    for key in sort(collect(union(keys(hA.raw_header), keys(hB.raw_header))))
        any(s -> occursin(s, key), ("balance", "closure", "fidelity", "replay", "residual", "steps", "geos_")) || continue
        a = get(hA.raw_header, key, "-"); b = get(hB.raw_header, key, "-")
        sa = first(string(a), 300); sb = first(string(b), 300)
        pr("  ", key, ": ", sa, sa == sb ? "  (same)" : "  |  " * sb, "\n")
    end
end
end
main()
close(rA); close(rB)
println("wrote ", outp, ".nc and .txt")
