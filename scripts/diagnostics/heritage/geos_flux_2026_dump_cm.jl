# Dump the sum of cm (and of vdiff_qv, and the start/end m) over windows w1..w2
# of a transport binary to NetCDF for the Python OMEGA cross-check.
#   julia --project=. scripts/diagnostics/heritage/geos_flux_2026_dump_cm.jl bin out.nc w1 w2
#
# Input of geos_flux_2026_omega_method_check.py (windows 1-3).
# Dims written (i, j, ifc|lev, panel) so Python/netCDF4 reads [panel, k, j, i].
using AtmosTransport, NCDatasets
using AtmosTransport.MetDrivers: TransportBinaryReader, load_window!, mesh_definition
using AtmosTransport.Grids: CubedSphereMesh

bin, outp = ARGS[1], ARGS[2]; w1 = parse(Int, ARGS[3]); w2 = parse(Int, ARGS[4])
r = TransportBinaryReader(bin; FT = Float64); h = r.header
Nc = h.geometry.Nc; Nz = h.nlevel
mesh = CubedSphereMesh(; FT = Float64, Nc = Nc, Hp = 0, definition = mesh_definition(r))
cm = zeros(Nc, Nc, Nz + 1, 6); qv = zeros(Nc, Nc, Nz, 6); m0 = zeros(Nc, Nc, Nz, 6)
for w in w1:w2
    d = load_window!(r, w)
    for p in 1:6
        cm[:, :, :, p] .+= d.cm[p]; qv[:, :, :, p] .+= d.vdiff.qv[p]
        w == w1 && (m0[:, :, :, p] .= d.m[p])
    end
end
isfile(outp) && rm(outp)
NCDataset(outp, "c") do ds
    ds.attrib["bin"] = bin; ds.attrib["windows"] = "$w1..$w2"; ds.attrib["flux_kind"] = string(h.flux_kind)
    defDim(ds, "i", Nc); defDim(ds, "j", Nc); defDim(ds, "ifc", Nz + 1); defDim(ds, "lev", Nz); defDim(ds, "panel", 6)
    defVar(ds, "cm_sum_kg", cm, ("i", "j", "ifc", "panel"))
    defVar(ds, "qv_sum", qv, ("i", "j", "lev", "panel"))
    defVar(ds, "m_start_kg", m0, ("i", "j", "lev", "panel"))
    defVar(ds, "area", Float64.(mesh.cell_areas), ("i", "j"))
    defVar(ds, "A_ifc", collect(Float64.(h.A_ifc)), ("ifc",)); defVar(ds, "B_ifc", collect(Float64.(h.B_ifc)), ("ifc",))
end
println("wrote $outp")
