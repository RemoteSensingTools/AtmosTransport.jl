# Vertical air-mass flux `cm` of a series of cubed-sphere transport binaries, as amounts, for
# geos_era5_2026_face_checks.py and geos_era5_2026_cm_checks.py (sections 4, 6 and 7 of the
# developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md).
#
#   julia -t8 --project=. scripts/diagnostics/heritage/geos_era5_2026_dump_cm.jl \
#       <out.nc> <day 1 binary> [<day 2 binary> ...]
#
# The binaries must be consecutive days; the date is the YYYYMMDD in the file name.
#
# Stored `cm` is not comparable between products: header `flux_kind` says whether it is the
# amount of the whole met window (GEOS native) or of one of the 2 * steps applications of a
# window (ERA5, MERRA-2). `window_factor` returns the factor to the window amount, and
# `closure_error` proves it on the first window: with the right factor the layer mass changes
# by exactly the convergence of the horizontal and vertical fluxes.
#
# The current reader rejects GEOS binaries written before the face correction; dump those with
# the environment of a checkout from before it.
#
# Output (kg per cell, positive downward), dimensions (i, j, ifc, panel, time), so numpy reads
# [time, panel, interface, j, i]:
#   cm          sums over fixed 3-hour intervals, all interfaces
#   cm_native   every met window, at the interfaces nearest to NATIVE_HPA (`native_ifc`, 1-based)
#   a, b        hybrid coefficients of the interfaces [Pa, 1]
#   start_date  (attribute) YYYYMMDD of the first binary
using AtmosTransport, Dates, NCDatasets
using AtmosTransport.MetDrivers: TransportBinaryReader, flux_application_seconds, flux_kind, section_view

const INTERVAL_SECONDS = 10_800.0
const SECONDS_PER_HOUR = 3600.0
const REFERENCE_PS = 1.0e5         # Pa; surface pressure at which interfaces are labelled
const NATIVE_HPA = (9.3, 28.4, 56.4, 78.5, 92.4, 150.4, 208.2, 337.5)
const MAX_CLOSURE_ERROR = 1.0e-3   # of the RMS layer-mass change; Float32 payloads give 1e-5 to 1e-4

"""Factor from the stored flux amount to the amount of the whole met window `w`."""
window_factor(r, w) =
    r.header.dt_met_seconds / flux_application_seconds(r.header.dt_met_seconds,
        r.header.steps_per_window_by_window[w], flux_kind(r))

"""Date in the name of a daily binary."""
function binary_date(path)
    found = match(r"(?<!\d)\d{8}(?!\d)", basename(path))
    found === nothing && error("no YYYYMMDD in the file name $(basename(path))")
    return Date(found.match, "yyyymmdd")
end

section(r, w, name, dims...) = reshape(section_view(r, w, name), dims...)

"""RMS over cells off the panel edges of (mass change - flux convergence) / RMS(mass change)."""
function closure_error(r)
    Nc, Nz = r.header.geometry.Nc, r.header.nlevel
    m0, m1 = (section(r, w, :m, Nc, Nc, Nz, 6) for w in 1:2)
    am = section(r, 1, :am, Nc + 1, Nc, Nz, 6)
    bm = section(r, 1, :bm, Nc, Nc + 1, Nz, 6)
    cm = section(r, 1, :cm, Nc, Nc, Nz + 1, 6)
    factor = window_factor(r, 1)
    residual = change = 0.0
    for p in 1:6, k in 1:Nz, j in 2:Nc-1, i in 2:Nc-1
        dm = Float64(m1[i, j, k, p]) - m0[i, j, k, p]
        convergence = Float64(am[i, j, k, p]) - am[i+1, j, k, p] + bm[i, j, k, p] -
                      bm[i, j+1, k, p] + cm[i, j, k, p] - cm[i, j, k+1, p]
        residual += abs2(dm - factor * convergence)
        change += abs2(dm)
    end
    return sqrt(residual / change)
end

function main(out, paths)
    days = binary_date.(paths)
    all(==(Day(1)), diff(days)) || error("binaries are not consecutive days: $days")
    readers = [TransportBinaryReader(p; FT = Float32) for p in paths]
    h = first(readers).header
    Nc, Nz = h.geometry.Nc, h.nlevel
    per_interval = round(Int, INTERVAL_SECONDS / h.dt_met_seconds)
    total = sum(r.header.nwindow for r in readers)
    hpa = (h.A_ifc .+ h.B_ifc .* REFERENCE_PS) ./ 100
    chosen = [argmin(abs.(hpa .- p)) for p in NATIVE_HPA]
    interval_sum = zeros(Nc, Nc, Nz + 1, 6)
    isfile(out) && rm(out)
    NCDataset(out, "c") do ds
        for (name, n) in (("i", Nc), ("j", Nc), ("ifc", Nz + 1), ("panel", 6), ("interval", total ÷ per_interval),
                          ("window", total), ("chosen", length(chosen)))
            defDim(ds, name, n)
        end
        ds.attrib["binaries"] = join(basename.(paths), ",")
        ds.attrib["start_date"] = Dates.format(first(days), "yyyymmdd")
        ds.attrib["flux_kind"] = string(flux_kind(first(readers)))
        ds.attrib["window_hours"] = h.dt_met_seconds / SECONDS_PER_HOUR
        defVar(ds, "a", Float64.(h.A_ifc), ("ifc",))
        defVar(ds, "b", Float64.(h.B_ifc), ("ifc",))
        defVar(ds, "native_ifc", chosen, ("chosen",))
        cm_out = defVar(ds, "cm", Float32, ("i", "j", "ifc", "panel", "interval"))
        native_out = defVar(ds, "cm_native", Float32, ("i", "j", "chosen", "panel", "window"))
        done = 0
        for r in readers
            error_ = closure_error(r)
            println(basename(r.path), ": flux_kind ", flux_kind(r), ", ", r.header.nwindow, " windows, steps ",
                    extrema(r.header.steps_per_window_by_window),
                    ", continuity error ", round(error_; sigdigits = 2), " with factor ",
                    round(window_factor(r, 1); digits = 6))
            error_ < MAX_CLOSURE_ERROR || error("stored fluxes do not close the layer mass: wrong flux_kind factor?")
            for w in 1:r.header.nwindow
                amount = window_factor(r, w) .* section(r, w, :cm, Nc, Nc, Nz + 1, 6)
                interval_sum .+= amount
                done += 1
                native_out[:, :, :, :, done] = Float32.(amount[:, :, chosen, :])
                if done % per_interval == 0
                    cm_out[:, :, :, :, done ÷ per_interval] = Float32.(interval_sum)
                    fill!(interval_sum, 0)
                end
            end
        end
    end
    println("wrote ", out)
end

main(ARGS[1], ARGS[2:end])
