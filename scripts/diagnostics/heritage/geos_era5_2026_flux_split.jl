# Upward tracer flux through LEVEL_HPA (dry pressure) in the band BAND of the two full-physics
# runs, split into resolved motion, parameterised convection and diffusion. Section 5 of the
# developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md.
#
#   julia -t8 --project=. scripts/diagnostics/heritage/geos_era5_2026_flux_split.jl <out prefix> \
#       <GEOS-IT run.nc> <GEOS-IT binaries> <ERA5 daily runs.nc> <ERA5 N320 binaries> [<hour> ...]
#
# The last three paths are patterns with {YYYYMMDD}. Hours count from 2021-12-01 00 UTC; the
# default is every 3 hours to 120 h. Each snapshot is combined with the forcing of the met window
# that ends at it.
#
# Fluxes through the interface k between layers k-1 (above) and k, positive upward, in
# mole fraction x kg m-2 s-1:
#   resolved    -cm (x[k-1] + x[k]) / 2, with the band mean of that mole fraction taken out of x,
#               so that a net flux of air does not count as tracer transport
#   convection  M (x_up - x[k-1]) for the updraft and M_down (x[k] - x_down) for the downdraft:
#               plume air against the air of the neighbouring layer that replaces it. The plumes
#               take up x of every layer they entrain from.
#   diffusion   D (x[k] - x[k-1]) with the exchange coefficient D of the run's own scheme: stored
#               in the ERA5 binaries, computed from the local Kz as in the model for GEOS-IT
# This is a diagnosis from snapshots: the model applies the same forcing implicitly and in turn.
# The band mean leaves out cells whose surface pressure is less than MARGIN_HPA above the level.
# Output: five-day means of every term, and total and convective flux of GEOS-IT against ERA5 by day.
using AtmosTransport, Dates, JSON3, NCDatasets, Printf
using AtmosTransport.MetDrivers: TransportBinaryReader, flux_application_seconds, flux_kind, section_view
using AtmosTransport.Operators.Convection.CMFMC: _derive_cmfmc_matrix_rates_column!
using AtmosTransport.Operators.Diffusion: PBLPhysicsParameters, _kz_exchange, _local_hb_column!,
                                          _virtual_temperature

const LEVEL_HPA, MARGIN_HPA = 700.0, 15.0
const BAND = (30.0, 70.0)                      # degrees north
const TRACERS = ("rn222", "co2_fossil", "co2_natural", "sf6")
const PRINT_SCALE = (1.0e24, 1.0e9, 1.0e9, 1.0e15)
const START = Date(2021, 12, 1)
const GRAVITY, R_DRY = 9.80665, 287.05
const N = 180

"""The forcing of a run: GEOS-IT (CMFMC convection, local Holtslag-Boville Kz) or ERA5 (TM5 fields)."""
abstract type Product end
struct GEOSIT <: Product end
struct ERA5 <: Product end

section(r, w, name, dims...) = reshape(Array(section_view(r, w, name)), dims...)
layers(r, w, name) = section(r, w, name, N, N, r.header.nlevel, 6)
surface(r, w, name) = section(r, w, name, N, N, 6)

"""Entrainment and detrainment of up- and downdraft [kg m-2 s-1] and the exchange coefficient data."""
function forcing(::ERA5, r, w, m, area)
    up, down = (layers(r, w, :entu), layers(r, w, :detu)), (layers(r, w, :entd), layers(r, w, :detd))
    return (; up, down, dkg = layers(r, w, :dkg), area)
end

function forcing(::GEOSIT, r, w, m, area)
    Nz = r.header.nlevel
    cmfmc, dtrain = section(r, w, :cmfmc, N, N, Nz + 1, 6), layers(r, w, :dtrain)
    entu, detu, kz = zero(m), zero(m), zero(m)
    surfaces = Tuple(surface(r, w, s) for s in (:pblh, :ustar, :pbl_hflux, :t2m))
    columns = Tuple(layers(r, w, s) for s in (:vdiff_u, :vdiff_v, :vdiff_t, :vdiff_qv))
    parameters = PBLPhysicsParameters{Float32}()
    Threads.@threads for p in 1:6
        panel(x::AbstractArray{<:Any,3}) = view(x, :, :, p)
        panel(x::AbstractArray{<:Any,4}) = view(x, :, :, :, p)
        for j in 1:N, i in 1:N
            _derive_cmfmc_matrix_rates_column!(panel(entu), panel(detu), panel(cmfmc), panel(dtrain), Nz, i, j)
            _local_hb_column!(panel(kz), panel(m), panel.(surfaces)..., panel.(columns)..., panel(area),
                              parameters, 0, i, j)
        end
    end
    tv = _virtual_temperature.(columns[3], columns[4], Float32)
    return (; up = (entu, detu), down = nothing, kz, m, area, tv)
end

"""Exchange coefficient [kg m-2 s-1] between layers k-1 and k; `edge` holds the interface pressures."""
exchange(::ERA5, f, edge, i, j, k, p) = f.dkg[i, j, k-1, p] / f.area[i, j, p]
function exchange(::GEOSIT, f, edge, i, j, k, p)
    depth(l) = R_DRY * f.tv[i, j, l, p] / GRAVITY * (edge[l+1] - edge[l]) / ((edge[l+1] + edge[l]) / 2)
    pair(x) = (x[i, j, k-1, p], x[i, j, k, p])
    return _kz_exchange(pair(f.m)..., pair(f.kz)..., depth(k - 1), depth(k)) / f.area[i, j, p]
end

"""Mass flux of a plume and its mole fraction at interface k, for layers visited in `order`."""
function plume(entrain, detrain, x, order)
    flux = mixing = 0.0
    for l in order
        inflow = flux + entrain[l]
        mixing = inflow > 0 ? (flux * mixing + entrain[l] * x[l]) / inflow : Float64(x[l])
        flux = max(inflow - detrain[l], 0.0)
    end
    return flux, mixing
end

convective(entrain, detrain, x, order, replaced) =
    ((flux, mixing) = plume(entrain, detrain, x, order); flux * (mixing - x[replaced]))

"""Fields at the level for one snapshot: (valid, air, updraft, face mole fraction, convection, diffusion)."""
function level_fields(product, r, w, nc, frame, area)
    Nz, cells = r.header.nlevel, (N, N, 6)
    m, cm = layers(r, w, :m), section(r, w, :cm, N, N, Nz + 1, 6)
    f = forcing(product, r, w, m, area)
    steps = r.header.steps_per_window_by_window[w]
    seconds = flux_application_seconds(r.header.dt_met_seconds, steps, flux_kind(r))      # time the stored cm covers
    x = [Float32.(nc[t].var[:, :, :, :, frame]) for t in TRACERS]          # (i, j, panel, layer), top first
    valid, air, updraft = falses(cells), zeros(cells), zeros(cells)
    face, conv, diff = (zeros(cells..., length(TRACERS)) for _ in 1:3)
    Threads.@threads for p in 1:6
        edge = zeros(Nz + 1)
        for j in 1:N, i in 1:N
            for k in 1:Nz
                edge[k+1] = edge[k] + GRAVITY * m[i, j, k, p] / area[i, j, p]
            end
            edge[end] >= (LEVEL_HPA + MARGIN_HPA) * 100 || continue
            k = argmin(abs.(view(edge, 2:Nz) .- LEVEL_HPA * 100)) + 1
            valid[i, j, p] = true
            air[i, j, p] = -cm[i, j, k, p] / seconds / area[i, j, p]
            up = map(a -> view(a, i, j, :, p), f.up)
            updraft[i, j, p] = first(plume(up..., view(x[1], i, j, p, :), Nz:-1:k))
            D = exchange(product, f, edge, i, j, k, p)
            for n in eachindex(TRACERS)
                column = view(x[n], i, j, p, :)
                face[i, j, p, n] = (column[k-1] + column[k]) / 2
                conv[i, j, p, n] = convective(up..., column, Nz:-1:k, k - 1)
                if f.down !== nothing
                    conv[i, j, p, n] -= convective(map(a -> view(a, i, j, :, p), f.down)..., column, 1:k-1, k)
                end
                diff[i, j, p, n] = D * (column[k] - column[k-1])
            end
        end
    end
    return (; valid, air, updraft, face, conv, diff, pbl = surface(r, w, :pblh))
end

mean_over(x, weight) = sum(x .* weight) / sum(weight)

"""Band means of one snapshot: rows tracers, columns resolved, convection, diffusion."""
function band_means(s, weight)
    fluxes = map(eachindex(TRACERS)) do n
        face = view(s.face, :, :, :, n)
        (mean_over(s.air .* (face .- mean_over(face, weight)), weight),
         mean_over(view(s.conv, :, :, :, n), weight), mean_over(view(s.diff, :, :, :, n), weight))
    end
    return stack(fluxes; dims = 1)
end

dated(pattern, day) = replace(pattern, "{YYYYMMDD}" => Dates.format(START + Day(day - 1), "yyyymmdd"))

function snapshot(product, run, binaries, hour, area)
    day, window = divrem(hour - 1, 24) .+ 1
    r = TransportBinaryReader(dated(binaries, day); FT = Float32)
    r.header.dt_met_seconds == 3600 || error("hourly met windows expected")
    NCDataset(dated(run, day)) do nc
        time = nc["time"].var[:]
        startswith(nc["time"].attrib["units"], "hours since $START") || error("unexpected time origin in $run")
        frame = findfirst(==(hour), time)
        frame === nothing && error("no snapshot at $hour h in $run")
        fields = level_fields(product, r, window, nc, frame, area)
        close(r)
        return fields
    end
end

function main(out, geos_run, geos_binaries, era5_run, era5_binaries, hours...)
    hours = isempty(hours) ? collect(3:3:120) : parse.(Int, collect(hours))
    lat, area = NCDataset(dated(geos_run, 1)) do nc
        (nc["lats"].var[:, :, :], Float32.(nc["cell_area"].var[:, :, :]))
    end
    band = (lat .> BAND[1]) .& (lat .< BAND[2])
    sources = ((GEOSIT(), geos_run, geos_binaries), (ERA5(), era5_run, era5_binaries))
    fluxes = [zeros(length(TRACERS), 3, length(hours)) for _ in sources]
    updraft, pbl = zeros(2), zeros(2)
    for (t, hour) in enumerate(hours)
        s = map(((product, run, binaries),) -> snapshot(product, run, binaries, hour, area), sources)
        weight = area .* band .* s[1].valid .* s[2].valid
        for n in 1:2
            fluxes[n][:, :, t] = band_means(s[n], weight)
            updraft[n] += mean_over(s[n].updraft, weight) / length(hours)
            pbl[n] += mean_over(s[n].pbl, area .* band) / length(hours)
        end
        println("done $hour h"); flush(stdout)
    end
    lines = ["Upward flux through $LEVEL_HPA hPa at $(BAND[1])-$(BAND[2]) N, mean of $(length(hours)) snapshots, " *
             "mole fraction x kg m-2 s-1, GEOS-IT / ERA5"]
    result = Dict{String,Any}("hours" => hours, "updraft_kg_m2_s" => updraft, "pbl_m" => pbl)
    average(run, n, keep) = (x = vec(sum(fluxes[run][n, :, keep]; dims = 2)) ./ count(keep); vcat(x, sum(x)))
    days = cld.(hours, 24)
    for (n, tracer) in enumerate(TRACERS)
        g, e = (average(run, n, trues(length(hours))) for run in 1:2)
        parts = [@sprintf("%s %.3f / %.3f", name, g[c] * PRINT_SCALE[n], e[c] * PRINT_SCALE[n])
                 for (c, name) in enumerate(("resolved", "convection", "diffusion", "total"))]
        push!(lines, @sprintf("  %-12s [%.0e] %s (%+.1f %%)", tracer, 1 / PRINT_SCALE[n], join(parts, ", "),
                              100 * (g[4] / e[4] - 1)))
        by_day = [100 * (average(1, n, days .== d) ./ average(2, n, days .== d) .- 1) for d in unique(days)]
        percent(c) = join([@sprintf("%+.0f", x[c]) for x in by_day], ", ")
        push!(lines, "               GEOS-IT against ERA5 by day [%]: total $(percent(4)); convection $(percent(2))")
        result[tracer] = Dict("GEOS-IT" => g, "ERA5" => e, "total_by_day_percent" => [x[4] for x in by_day],
                              "convection_by_day_percent" => [x[2] for x in by_day])
    end
    push!(lines, @sprintf("  updraft mass flux %.3e / %.3e kg m-2 s-1; boundary-layer depth %.0f / %.0f m",
                          updraft..., pbl...))
    foreach(println, lines)
    write(out * ".txt", join(lines, "\n") * "\n")
    open(io -> JSON3.write(io, result), out * ".json", "w")
end

main(ARGS...)
