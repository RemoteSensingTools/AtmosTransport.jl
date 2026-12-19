# Write the GEOS native C180 and C720 cell areas [m^2] of the repository's
# source grid as raw Float64 [i, j] (numpy [j, i]) for the Python checks
# geos_flux_2026_*.py, which read them from $GEOS_FLUX_AREAS.
#
#   julia --project=. scripts/diagnostics/heritage/geos_flux_2026_dump_areas.jl <out_dir>
#
# The last column printed is the total area over the sphere area (should be 1).
using AtmosTransport
const P = AtmosTransport.Preprocessing
const G = P.GEOS

out_dir = mkpath(ARGS[1])
coefficients = joinpath(pkgdir(AtmosTransport), "config", "geos_L72_coefficients.toml")
for (Nc, S) in ((180, G.GEOSITSettings), (720, G.GEOSFPSettings))
    s = S(root_dir = "/nonexistent", Nc = Nc, coefficients_file = coefficients)
    mesh = G.source_grid(s; FT = Float64)
    A = Array{Float64}(mesh.cell_areas)
    println(Nc, " ", size(A), " ", sum(A) * 6 / (4pi * AtmosTransport.Parameters.EARTH_RADIUS^2))
    open(joinpath(out_dir, "areas_C$(Nc).bin"), "w") do io; write(io, A); end
end
