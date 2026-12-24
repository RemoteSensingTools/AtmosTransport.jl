#!/usr/bin/env python3
"""The vertical air-mass flux `cm` of the GEOS-IT, MERRA-2 and ERA5 transport binaries compared, from
the dumps of geos_era5_2026_dump_cm.jl. Sections 4 and 7 of the developer note
GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md.

  H=scripts/diagnostics/heritage
  python3 -I $H/geos_era5_2026_cm_checks.py ripple <out prefix> --grid <any C180 run of this grid> \
      --cm G=<geosit cm.nc> M=<merra2 cm.nc> E=<era5 L72 cm.nc> E137=<era5 N320 cm.nc>
  GEOS_IT_ROOT=<GEOS-IT C180 archive> python3 -I $H/geos_era5_2026_cm_checks.py omega <out prefix> \
      --grid <run> --cm G=<geosit cm.nc>
  GEOS_IT_ROOT=... MERRA2_ROOT=<MERRA-2 0.5x0.625 archive in GEOS-Chem format> \
      python3 -I $H/geos_era5_2026_cm_checks.py ascent <out prefix> --grid <run> \
      --cm G=... M=... E=... E137=... [--run G=... M=... E=...] [--season 20211201 20220228]

ripple   grid-scale part of cm at single interfaces, 80-30 S, native met windows:
         steady share   part of the variance that stays in place (`steady_share`);
         rotation       correlation of the 5-day-mean map with itself turned by 90, 180 and 270
                        degrees about the Earth's axis. The cubed-sphere grid maps onto itself,
                        orography and weather do not. Null: the turned map also shifted along rows;
         products       correlation of the 5-day-mean maps of two products, cell by cell.
         A second table compares the grid-scale RMS of 3-hour means between the products in three
         latitude regions, and tells whether the GEOS-IT pattern stays in place: correlation with
         the pattern 24 h later, and variation of its amplitude over the intervals. A third table
         gives the ratio to E in single layers on the first day, for the tracer after 3 h.
omega    layer-mean cm of GEOS-IT (label G) against archived A3dyn OMEGA: all cells, grid scale, and
         grid scale after one pass of the del2 filter that FV3 applies to omega before the output,
         with its coded coefficient (GEOS-ESM/GFDL_atmos_cubed_sphere, model/fv_dynamics.F90,
         `del2_cubed(omga, 0.18*da_min, ..., nf_omega)`), all metric factors set to one
ascent   mean vertical motion over the equator in the binaries and in archived OMEGA, the change of
         the pressure-only tracer, and archived GEOS-IT and MERRA-2 OMEGA over a season: monthly
         means, days with ascent, the eight times of day, the mean over 30S-30N, temperature, and
         the heating that balances the ascent

"Grid scale" is x minus the mean of its four neighbours, off the panel edges. Vertical motion is
positive downward. Cells are unweighted in ripple and omega and area weighted in ascent. The days
compared with the archive are those of the dump, from its start date.
"""
import argparse
import datetime
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree

import geos_era5_2026_common as C
import geos_flux_2026_colres as colres

SECONDS = 10800.0                          # length of a dump interval and of an archive record
PER_DAY = 8
ROTATIONS = (90, 180, 270)
NULL_SHIFTS = (7, -7, 13, -13, 23, -23, 37, -37)
REGION_INTERFACES_HPA = (140.0, 180.0, 220.0)
PATTERN_LAG, PATTERN_STARTS = 8, 3         # intervals: 24 h later, every third start
FIRST_DAY_LAYERS = [40, 41, 42, 43, 44]
OMEGA_FILTER = 0.18                        # coefficient of FV3's omega filter, times the smallest cell area
OMEGA_LAYERS = [1, 11, 17, 23, 31, 34, 37, 40, 42, 43, 44, 47, 50, 56, 63, 69]
EQUATOR = 8.0                              # degrees
ASCENT_LAYERS = np.arange(19, 39)
ASCENT_BANDS = {"10-20 hPa": np.arange(25, 29), "4-6 hPa": np.arange(21, 23)}
TROPICS = 30.0                             # degrees; belt that contains a closed equatorial cell
PEAK_LAYER = 27                            # 15 hPa, layer of the largest ascent
TRACER_HOURS = 120.0
GAS_CONSTANT = 287.05                      # J kg-1 K-1, dry air
HEAT_CAPACITY = 1004.7                     # J kg-1 K-1, dry air at constant pressure
UNIT = 1.0e-4                              # Pa/s, unit of the printed vertical motion
SEASON_PROCESSES = 8


def dates_from(first, count):
    """`count` consecutive days as YYYYMMDD."""
    start = datetime.datetime.strptime(first, "%Y%m%d")
    return [(start + datetime.timedelta(days=n)).strftime("%Y%m%d") for n in range(count)]


class Dump:
    """cm [kg per cell and interval], converted to pressure velocity [Pa/s]."""

    def __init__(self, path, area):
        self.data = Dataset(path)
        self.data.set_auto_mask(False)
        self.scale = C.GRAVITY / area
        self.count = self.data.dimensions["interval"].size
        self.interface_hpa = (self.data["a"][:] + self.data["b"][:] * C.REFERENCE_PS_PA) / 100
        self.mid_hpa = 0.5 * (self.interface_hpa[1:] + self.interface_hpa[:-1])
        self.window_hours = float(self.data.window_hours)
        self.dates = dates_from(self.data.start_date, self.count // PER_DAY)

    def layer(self, n):
        """(layer, panel, j, i) for 3-hour interval n: mean of the two interfaces of each layer."""
        w = np.moveaxis(self.data["cm"][n].astype(float), 1, 0) * self.scale / SECONDS
        return 0.5 * (w[:-1] + w[1:])

    def native(self, n):
        """Every met window at the n-th chosen interface: its pressure [hPa] and (window, panel, j, i)."""
        w = self.data["cm_native"][:, :, n].astype(float) * self.scale / (self.window_hours * 3600)
        return float(self.interface_hpa[self.data["native_ifc"][n] - 1]), w


def correlation(x, y):
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


def ripple(dumps, grid, args, report):
    region = C.region_mask(grid.lat, C.MAIN_REGION)
    tree = cKDTree(C.unit_vectors(grid.lon, grid.lat).reshape(-1, 3))
    turned = []
    for angle in ROTATIONS:
        distance, index = tree.query(C.unit_vectors(grid.lon + angle, grid.lat).reshape(-1, 3))
        assert distance.max() < C.CORNER_MERGE_RADIUS, "the grid does not map onto itself"
        turned.append(index)
    whole = np.zeros((6, C.NC, C.NC), bool)
    whole[:, 1:-1, 1:-1] = region

    def turned_correlation(field, other):
        values = []
        for index in turned:
            x, y = field[whole], other.ravel()[index][whole.ravel()]
            ok = np.isfinite(x) & np.isfinite(y)
            values.append(correlation(x[ok], y[ok]))
        return float(np.mean(values))

    report.line("product  interface   grid-scale RMS   steady   rotation (null mean, sd)")
    for n in range(next(iter(dumps.values())).data.dimensions["chosen"].size):
        maps = {}
        for label, dump in dumps.items():
            hpa, w = dump.native(n)
            grid_scale = C.laplacian(w)
            cells = grid_scale[:, region]
            hours = np.arange(len(w)) * dump.window_hours
            mean = np.full((6, C.NC, C.NC), np.nan)
            mean[:, 1:-1, 1:-1] = maps[label] = grid_scale.mean(0)
            null = [turned_correlation(mean, np.roll(mean, s, -1)) for s in NULL_SHIFTS]
            row = {"hPa": hpa, "rms_1e-4_Pa_s": float(C.rms(cells) / UNIT),
                   "steady": C.steady_share(cells, hours), "rotation": turned_correlation(mean, mean),
                   "null_mean": float(np.mean(null)), "null_sd": float(np.std(null))}
            report.data[f"{label}|{n}"] = row
            report.line(f"  {label:5s} {hpa:6.1f} hPa {row['rms_1e-4_Pa_s']:8.2f}e-4 Pa/s   {row['steady']:.3f}   "
                        f"{row['rotation']:+.3f} ({row['null_mean']:+.3f}, {row['null_sd']:.3f})")
        labels = list(maps)
        pairs = {f"{a}-{b}": correlation(maps[a][region], maps[b][region])
                 for i, a in enumerate(labels) for b in labels[i + 1:]}
        report.data[f"products|{n}"] = pairs
        report.line("        cell by cell, products: " + ", ".join(f"{pair} {x:+.2f}" for pair, x in pairs.items()))
    region_table(dumps, grid, report)
    first_day_table({l: dumps[l] for l in ("E", "G", "M")}, grid, report)


def first_day_table(dumps, grid, report):
    """Grid-scale vertical motion in single layers over that of E: first interval, and all of day 1."""
    report.line("grid-scale RMS of the layer-mean motion over that of E: first 3 hours; 3-hour means of day 1")
    index = np.array(FIRST_DAY_LAYERS) - 1
    fields = {l: C.laplacian(np.stack([d.layer(n)[index] for n in range(PER_DAY)])) for l, d in dumps.items()}
    for region in C.REGIONS:
        mask = C.region_mask(grid.lat, region)
        for i, k in enumerate(FIRST_DAY_LAYERS):
            size = {l: (C.rms(f[0, i][mask]), C.rms(f[:, i][:, mask])) for l, f in fields.items()}
            row = {f"{l}/E": [float(x / y) for x, y in zip(size[l], size["E"])] for l in dumps if l != "E"}
            report.data[f"first day|{region}|k{k}"] = row
            report.line(f"  {region:8s} k{k} ({C.L72_MID_HPA[k - 1]:.0f} hPa) "
                        + ", ".join(f"{l} {x:.2f}; {y:.2f}" for l, (x, y) in row.items()))


def region_table(dumps, grid, report):
    """Grid-scale RMS of 3-hour means against both ERA5 builds, and persistence of the GEOS-IT pattern."""
    report.line("grid-scale RMS of 3-hour means, ratios; GEOS-IT pattern: correlation 24 h apart, variation of the "
                "amplitude")
    for target in REGION_INTERFACES_HPA:
        index = {l: int(np.argmin(np.abs(d.interface_hpa - target))) for l, d in dumps.items()}
        fields = {l: C.laplacian(d.data["cm"][:, :, index[l]].astype(float) * d.scale / SECONDS)
                  for l, d in dumps.items()}
        for region in C.REGIONS:
            mask = C.region_mask(grid.lat, region)
            cells = {l: f[:, mask] for l, f in fields.items()}
            size = {l: float(C.rms(x)) for l, x in cells.items()}
            g = cells["G"]
            later = np.mean([correlation(g[t], g[t + PATTERN_LAG])
                             for t in range(0, len(g) - PATTERN_LAG, PATTERN_STARTS)])
            amplitude = C.rms(g, axis=1)
            row = {"G/E": size["G"] / size["E"], "G/E137": size["G"] / size["E137"],
                   "E137/E": size["E137"] / size["E"],
                   "lag24h": float(later), "variation": float(amplitude.std() / amplitude.mean())}
            report.data[f"region|{target:g}|{region}"] = row
            report.line(f"  {target:5.0f} hPa (E {dumps['E'].interface_hpa[index['E']]:.1f}, E137 "
                        f"{dumps['E137'].interface_hpa[index['E137']]:.1f}) {region:8s} "
                        + ", ".join(f"{k} {x:.2f}" for k, x in row.items()))


def omega_records(date, records, layers):
    """Archived OMEGA [Pa/s] of 1-based layers, (record, layer, panel, j, i)."""
    with Dataset(f"{colres.IT}/{date}/GEOSIT.{date}.A3dyn.C180.nc") as d:
        d.set_auto_mask(False)
        stored = len(C.L72_MID_HPA) - np.asarray(layers)      # the archive starts at the surface
        low, high = stored.min(), stored.max() + 1
        return d["OMEGA"][records, low:high].astype(float)[:, stored - low]


def omega(dumps, grid, args, report):
    dump = dumps["G"]
    rows, index = {}, np.array(OMEGA_LAYERS) - 1
    damping = 4 * OMEGA_FILTER * grid.area.min() / C.interior(grid.area)       # of the laplacian of common.py
    for day, date in enumerate(dump.dates):
        for record in range(PER_DAY):
            w, o = dump.layer(day * PER_DAY + record)[index], omega_records(date, [record], OMEGA_LAYERS)[0]
            lw, lo = C.laplacian(w), C.laplacian(o)
            lf = C.laplacian(C.interior(w) - damping * lw)
            for region, bounds in C.REGIONS.items():
                mask, inner = C.lat_band(grid.lat, *bounds), C.region_mask(grid.lat, region)
                for i, k in enumerate(OMEGA_LAYERS):
                    pairs = ((w[i][mask], o[i][mask]), (lw[i][inner], lo[i][inner]),
                             (lf[i][C.interior(inner)], C.interior(lo[i])[C.interior(inner)]))
                    rows.setdefault((region, k), []).append([(correlation(a, b), C.rms(a), C.rms(b)) for a, b in pairs])
    report.line(f"GEOS-IT binary cm against A3dyn OMEGA, {dump.dates[0]}-{dump.dates[-1]}: correlation and RMS "
                f"ratio cm/OMEGA, all cells | grid scale | grid scale, cm filtered as FV3 filters omega\n"
                "(means over the 3-hour intervals; ratio of mean RMS)")
    for (region, k), values in rows.items():
        row = [float(x) for r, a, b in np.mean(values, axis=0) for x in (r, a / b)]
        report.data[f"{region}|k{k}"] = row
        report.line(f"  {region:8s} k{k:2d} ({C.L72_MID_HPA[k - 1]:7.2f} hPa)  "
                    + " | ".join(f"{r:.3f} {x:.3f}" for r, x in zip(row[::2], row[1::2])))


def belt_weights(lat, area, width=EQUATOR):
    w = np.where(np.abs(lat) < width, area, 0.0)
    return w / w.sum()


def layer_band(profile, layers, first):
    """Mean over 1-based layers weighted by their thickness; profile starts at layer `first`."""
    a, b = colres.l72_coefficients()
    thickness = np.diff(a + b * C.REFERENCE_PS_PA)[layers - 1]
    return (profile[..., layers - first] * thickness).sum(-1) / thickness.sum()


def day_profiles(job):
    """Archived OMEGA [Pa/s] of the eight 3-hour means and daily mean temperature, averaged over
    each belt, layers ASCENT_LAYERS: ({belt: (record, layer)}, {belt: (layer,)})."""
    product, date, weights = job
    if product == "GEOS-IT":
        names = [f"{colres.IT}/{date}/GEOSIT.{date}.{c}.C180.nc" for c in ("A3dyn", "I3")]
    else:
        names = [f"{os.environ['MERRA2_ROOT']}/{date[:4]}/{date[4:6]}/MERRA2.{date}.{c}.05x0625.nc4"
                 for c in ("A3dyn", "I3")]
    stored = len(C.L72_MID_HPA) - ASCENT_LAYERS                # both archives start at the surface
    fields = []
    for path, name in zip(names, ("OMEGA", "T")):
        with Dataset(path) as d:
            d.set_auto_mask(False)
            x = d[name][:, stored.min():stored.max() + 1].astype(float)[:, ::-1]
            fields.append(x.reshape(x.shape[0], x.shape[1], -1))
    return ({belt: fields[0] @ w for belt, w in weights.items()},
            {belt: (fields[1] @ w).mean(0) for belt, w in weights.items()})


def archive_weights(product, grid, date):
    """Flattened belt weights on the grid of the archive."""
    if product == "GEOS-IT":
        lat, area = grid.lat, grid.area
    else:
        with Dataset(f"{os.environ['MERRA2_ROOT']}/{date[:4]}/{date[4:6]}/MERRA2.{date}.I3.05x0625.nc4") as d:
            lat = np.repeat(np.asarray(d["lat"][:], float)[:, None], d.dimensions["lon"].size, axis=1)
        area = np.cos(np.deg2rad(lat))
    return {belt: belt_weights(lat, area, belt).ravel() for belt in (EQUATOR, TROPICS)}


def archived_motion(product, grid, dates):
    """OMEGA (day, record, layer) and temperature (day, layer) per belt."""
    weights = archive_weights(product, grid, dates[0])
    with ProcessPoolExecutor(SEASON_PROCESSES) as pool:
        days = list(pool.map(day_profiles, [(product, d, weights) for d in dates]))
    return {belt: (np.array([o[belt] for o, _ in days]), np.array([t[belt] for _, t in days])) for belt in weights}


def ascent_speed(omega, temperature):
    """Geometric vertical velocity [mm/s], positive upward."""
    pressure = C.L72_MID_HPA[ASCENT_LAYERS - 1] * 100
    return -omega * GAS_CONSTANT * temperature / (pressure * C.GRAVITY) * 1000


def balancing_heating(speed, temperature):
    """Diabatic heating [K/day] that keeps the temperature profile in place against `speed` [mm/s]."""
    slope = np.gradient(temperature, np.log(C.L72_MID_HPA[ASCENT_LAYERS - 1]))
    lapse = -slope * C.GRAVITY / (GAS_CONSTANT * temperature)                   # dT/dz, K/m
    return speed / 1000 * (lapse + C.GRAVITY / HEAT_CAPACITY) * 86400


def season_table(grid, dates, report):
    first, months = ASCENT_LAYERS[0], sorted({d[:6] for d in dates})
    peak = PEAK_LAYER - first
    for product in ("GEOS-IT", "MERRA-2") if os.environ.get("MERRA2_ROOT") else ("GEOS-IT",):
        motion = archived_motion(product, grid, dates)
        o, t = motion[EQUATOR]
        speed = ascent_speed(o, t[:, None])
        wide = ascent_speed(*(x if x.ndim == 2 else x.mean(1) for x in motion[TROPICS]))
        report.line(f"archived {product} OMEGA, {len(dates)} days: daily means [{UNIT:g} Pa/s] and vertical "
                    f"velocity at {C.L72_MID_HPA[PEAK_LAYER - 1]:.0f} hPa [mm/s, up]")
        for month in months:
            days = np.array([d[:6] == month for d in dates])
            for name, band in ASCENT_BANDS.items():
                x = layer_band(o.mean(1), band, first)[days] / UNIT
                up = int((x < 0).sum())
                report.data[f"season|{product}|{name}|{month}"] = [float(x.mean()), float(x.min()), float(x.max()),
                                                                   up, len(x)]
                report.line(f"  {month} {name:9s}: mean {x.mean():+.2f}, daily {x.min():+.2f} to {x.max():+.2f}, "
                            f"ascent on {up} of {len(x)} days")
            slots = speed[days, :, peak].mean(0)
            profile = t[days].mean(0)
            row = {"mean": float(slots.mean()), "times of day": slots.tolist(),
                   "30S-30N": float(wide[days, peak].mean()), "T": float(profile[peak]),
                   "heating": float(balancing_heating(speed[days].mean((0, 1)), profile)[peak])}
            report.data[f"season|{product}|speed|{month}"] = row
            report.line(f"  {month} at k{PEAK_LAYER}: {row['mean']:+.2f} mm/s; by time of day {slots.min():+.2f} "
                        f"to {slots.max():+.2f}; mean over {TROPICS:g}S-{TROPICS:g}N {row['30S-30N']:+.2f}; "
                        f"{row['T']:.1f} K; balanced by {row['heating']:+.2f} K/day")


def ascent(dumps, grid, args, report):
    weights, first, index = belt_weights(grid.lat, grid.area), ASCENT_LAYERS[0], ASCENT_LAYERS - 1
    pressure = C.L72_MID_HPA[index]
    days = dumps["G"].dates
    columns = {}
    for label, dump in dumps.items():
        w = np.mean([np.einsum("kpji,pji->k", dump.layer(n), weights) for n in range(dump.count)], axis=0)
        columns[f"cm {label}"] = np.interp(np.log(pressure), np.log(np.maximum(dump.mid_hpa, 1e-6)), w) / UNIT
    o, t = archived_motion("GEOS-IT", grid, days)[EQUATOR]
    columns["OMEGA GEOS-IT"] = o.mean((0, 1)) / UNIT
    if os.environ.get("MERRA2_ROOT"):
        columns["OMEGA MERRA-2"] = archived_motion("MERRA-2", grid, days)[EQUATOR][0].mean((0, 1)) / UNIT
    report.line(f"area-weighted mean over {EQUATOR:g}S-{EQUATOR:g}N, vertical motion [{UNIT:g} Pa/s, positive "
                f"downward]: {days[0]}-{days[-1]}")
    report.line("    k    hPa " + "".join(f"{c:>15s}" for c in columns))
    for i, k in enumerate(ASCENT_LAYERS):
        report.line(f"  {k:3d} {pressure[i]:6.2f} " + "".join(f"{x[i]:+15.2f}" for x in columns.values()))
    for name, layers in ASCENT_BANDS.items():
        row = {c: float(layer_band(x, layers, first)) for c, x in columns.items()}
        report.data[name] = row
        report.line(f"  {name:10s} " + "".join(f"{x:+15.2f}" for x in row.values()))
    report.data["profiles"] = {"k": ASCENT_LAYERS.tolist(), **{c: x.tolist() for c, x in columns.items()}}
    peak = PEAK_LAYER - first
    speed = ascent_speed(o.mean((0, 1)), t.mean(0))[peak]
    scale_height = GAS_CONSTANT * t.mean(0)[peak] / C.GRAVITY / 1000            # km
    rise = speed * TRACER_HOURS * 3600 / 1e6
    report.data["peak"] = {"mm_s": float(speed), "T": float(t.mean(0)[peak]), "km": float(rise)}
    report.line(f"  archived GEOS-IT OMEGA at k{PEAK_LAYER}: {speed:.2f} mm/s up at {t.mean(0)[peak]:.0f} K, "
                f"{rise:.2f} km in {TRACER_HOURS:.0f} h")
    for label, run in C.parse_runs(args.run).items():
        change = [np.einsum("kpji,pji->k", run.field("logp", run.at(h))[index], weights)
                  for h in (TRACER_HOURS, 0.0)]
        x = (change[0] - change[1]) * 1e6
        report.data.setdefault("dlogp", {})[label] = x.tolist()
        report.line(f"  change of the pressure-only tracer, 0-{TRACER_HOURS:.0f} h, run {label} [1e-6 mol/mol = "
                    f"change of ln p]: "
                    + ", ".join(f"k{k} {x[k - first]:+.3f}" for k in np.concatenate(list(ASCENT_BANDS.values())))
                    + f"; at k{PEAK_LAYER} air from {x[peak] * scale_height:+.2f} km below")
    if args.season:
        start, stop = (datetime.datetime.strptime(d, "%Y%m%d") for d in args.season)
        season_table(grid, dates_from(args.season[0], (stop - start).days + 1), report)


def main():
    checks = {f.__name__: f for f in (ripple, omega, ascent)}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=checks)
    ap.add_argument("out")
    ap.add_argument("--grid", required=True, metavar="FILE")
    ap.add_argument("--cm", nargs="+", required=True, metavar="LABEL=FILE")
    ap.add_argument("--run", nargs="*", default=[], metavar="LABEL=FILE")
    ap.add_argument("--season", nargs=2, metavar="YYYYMMDD")
    args = ap.parse_args()
    grid = C.parse_runs([f"grid={args.grid}"])["grid"]
    dumps = {label: Dump(path, grid.area) for label, path in C.labelled(args.cm).items()}
    if "G" not in dumps or len({d.data.start_date for d in dumps.values()}) > 1:
        sys.exit("--cm needs G=<GEOS-IT dump>, and all dumps must start on the same day")
    report = C.Report()
    checks[args.check](dumps, grid, args, report)
    report.save(args.out)


if __name__ == "__main__":
    main()
