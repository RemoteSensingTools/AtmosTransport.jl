#!/usr/bin/env python3
"""Differences A - B of two runs from their geos_era5_2026_sections.py files.
Sections 5 and 6 of the developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md.

  python3 -I scripts/diagnostics/heritage/geos_era5_2026_differences.py <out prefix> <a.npz> <b.npz> \
      [--labels GEOS-IT ERA5] [--times 0 24 72 120 mean] [--figures <dir>]

Column means are area weighted over the native cells. Sections are zonal means on common
dry-pressure layers and 2 degree bins; their statistics are weighted by the mean air mass of
the two runs and leave out cells with less than 10 % of the layer above ground in either run.
Time "mean" is the difference of the time-mean fields over all snapshots (including t = 0),
not the mean of the snapshot statistics.

Output: <out prefix>.txt and .json with
  1 statistics of the column-mean difference and section RMS in three pressure bands
  2 mean difference in latitude-pressure boxes, each run on its own layers, split exactly at the box
    edges; in per cent of B at 30-70 N for tracers that start at zero; and the number of snapshots
    after t = 0 in which A is higher
  3 part of the difference that is there at t = 0, and its relation to the column air mass
  4 RMS of the column-mean difference by latitude band and the largest cells
  5 RMS of the column-mean difference after averaging over n x n cells
Figures (--figures): <tracer>_<time>.png with maps and sections of A, B and A - B.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import geos_era5_2026_common as C

PRESSURE_BANDS = {"p > 300 hPa": (300, np.inf), "100-300 hPa": (100, 300), "p < 100 hPa": (-1, 100)}
LATITUDE_BANDS = [(-90, -60), (-60, -30), (-30, 30), (30, 60), (60, 90)]
ZERO_START = ("co2_fossil", "rn222")       # tracers without initial field: per cent of B is meaningful
PERCENT_LATITUDES = (30, 70)
AIR_DIFFERENCE = 0.01                      # relative difference of column dry air that is counted
RANGE_HOURS = (12, 120)                    # snapshots of the ranges of table 2
BLOCKS = (1, 4, 12, 30)                    # cells; about 0.5, 2, 6 and 15 degrees
LARGEST = 5
SECTION_TOP_HPA = {"rn222": 100.0, "co2_fossil": 10.0}    # top of the figures; 1 hPa otherwise
MID_HPA = 0.5 * (C.SECTION_EDGES_HPA[1:] + C.SECTION_EDGES_HPA[:-1])


class Pair:
    """The two runs, on the same grid and snapshot times."""

    def __init__(self, a, b):
        self.a, self.b = np.load(a), np.load(b)
        for key in ("lat", "lon", "area", "hours"):
            x, y = self.a[key], self.b[key]
            assert x.shape == y.shape and np.allclose(x, y), f"the two files differ in {key}"
        self.lat, self.area, self.hours = (self.a[k] for k in ("lat", "area", "hours"))
        self.lon = self.a["lon"] % 360
        self.tracers = [str(t) for t in self.a["tracers"]]
        assert self.tracers == [str(t) for t in self.b["tracers"]], "different tracers, or in another order"

    def index(self, time):
        return time if time == "mean" else int(np.flatnonzero(np.isclose(self.hours, float(time)))[0])

    def columns(self, tracer, time):
        i, scale = self.index(time), C.UNITS[tracer][0]
        pick = lambda x: (x.astype(float).mean(0) if i == "mean" else x[i].astype(float)) * scale
        return pick(self.a[f"cm_{tracer}"]), pick(self.b[f"cm_{tracer}"])

    def sections(self, tracer, time):
        """Sections of A and B (NaN where not used) and the weight of their difference."""
        i, scale, out, masses = self.index(time), C.UNITS[tracer][0], [], []
        for d in (self.a, self.b):
            chi, mass = d[f"sec_{tracer}"], d["sec_mass"]
            if i == "mean":
                total = mass.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    chi = np.where(mass > 0, np.nan_to_num(chi) * mass, 0.0).sum(0) / total
                mass = total / len(self.hours)
            else:
                chi, mass = chi[i], mass[i]
            out.append(chi * scale)
            masses.append(mass)
        used = np.minimum(*(C.coverage(m, self.lat, self.area) for m in masses)) >= C.COVERAGE_MIN
        return np.where(used, out[0], np.nan), np.where(used, out[1], np.nan), 0.5 * sum(masses)


def filled(tracer, times):
    """Times at which the tracer has a field: those without initial field start at zero."""
    return [t for t in times if not (tracer in ZERO_START and t == "0")]


def band_rms(d, w):
    return {name: C.weighted_rms(d[(MID_HPA > low) & (MID_HPA <= high)], w[(MID_HPA > low) & (MID_HPA <= high)])
            for name, (low, high) in PRESSURE_BANDS.items()}


def statistics_table(pair, times, report):
    report.line("TABLE 1  column means (area weighted) and section RMS (air-mass weighted)")
    report.line(f"{'tracer':12s}{'time':>6s} {'unit':>13s} {'mean A':>10s} {'mean B':>10s} {'mean A-B':>10s} "
                f"{'RMS':>9s} {'max':>8s} {'r':>7s} |"
                + "".join(f"{b:>12s}" for b in PRESSURE_BANDS))
    for tracer in pair.tracers:
        for time in filled(tracer, times):
            a, b = pair.columns(tracer, time)
            sa, sb, w = pair.sections(tracer, time)
            d = a - b
            row = {"mean_A": C.weighted_mean(a, pair.area), "mean_B": C.weighted_mean(b, pair.area),
                   "mean_difference": C.weighted_mean(d, pair.area), "rms_difference": C.weighted_rms(d, pair.area),
                   "max_difference": float(np.abs(d).max()), "correlation": C.weighted_correlation(a, b, pair.area),
                   "section_rms": band_rms(sa - sb, w)}
            report.data.setdefault("table1", {})[f"{tracer}|{time}"] = row
            report.line(f"{tracer:12s}{time:>6s} {C.UNITS[tracer][1]:>13s} {row['mean_A']:10.5g} "
                        f"{row['mean_B']:10.5g} {row['mean_difference']:10.2g} "
                        f"{row['rms_difference']:9.3g} {row['max_difference']:8.3g} {row['correlation']:7.4f} |"
                        + "".join(f"{x:12.3g}" for x in row["section_rms"].values()))


def box_table(pair, times, report):
    report.line("\nTABLE 2  box means: A - B (B); for tracers that start at zero also in per cent of B, with the range "
                f"over the snapshots {RANGE_HOURS[0]}-{RANGE_HOURS[1]} h")
    late = (pair.hours >= RANGE_HOURS[0]) & (pair.hours <= RANGE_HOURS[1])
    for t, tracer in enumerate(pair.tracers):
        for n, (name, bounds) in enumerate(C.BOXES.items()):
            a, b = (d["box"][:, t, n] * C.UNITS[tracer][0] for d in (pair.a, pair.b))
            percent = tracer in ZERO_START and bounds[0] == PERCENT_LATITUDES
            ratio = 100 * (a[late] / b[late] - 1) if percent else None
            started = pair.hours > 0
            higher = int((a[started] > b[started]).sum())
            for time in filled(tracer, times):
                i = pair.index(time)
                x, y = (v.mean() if i == "mean" else v[i] for v in (a, b))
                row = {"difference": float(x - y), "B": float(y), "snapshots_A_higher": higher,
                       "snapshots": int(started.sum())}
                text = ""
                if percent:
                    row.update(percent=float(100 * (x / y - 1)), range=[float(ratio.min()), float(ratio.max())])
                    text = f" = {row['percent']:+.1f} % (range {ratio.min():+.0f} to {ratio.max():+.0f} %)"
                report.data.setdefault("table2", {})[f"{tracer}|{time}|{name}"] = row
                report.line(f"  {tracer:12s}{time:>6s} {name:22s} {x - y:+.3g} ({y:.4g}) "
                            f"{C.UNITS[tracer][1]}{text}; "
                            f"A > B in {higher} of {started.sum()} snapshots")


def initial_table(pair, times, report):
    report.line("\nTABLE 3  difference present at t = 0: RMS of d(t), d(0) and d(t) - d(0), column mean | section "
                "bands")
    for tracer in pair.tracers:
        if tracer in ZERO_START or 0 not in pair.hours:
            continue
        start = np.subtract(*pair.columns(tracer, "0"))
        sa0, sb0, w0 = pair.sections(tracer, "0")
        for time in [t for t in times if t not in ("0", "mean")]:
            d = np.subtract(*pair.columns(tracer, time))
            sa, sb, w = pair.sections(tracer, time)
            row = {"column": [C.weighted_rms(x, pair.area) for x in (d, start, d - start)],
                   "correlation": C.weighted_correlation(d, start, pair.area),
                   "section_start": band_rms(sa0 - sb0, w0),
                   "section_change": band_rms(sa - sb - (sa0 - sb0), w)}
            report.data.setdefault("table3", {})[f"{tracer}|{time}"] = row
            report.line(f"  {tracer:12s}{time:>5s} h  " + ", ".join(f"{x:.3g}" for x in row["column"])
                        + f", r(d(t), d(0)) = {row['correlation']:.2f} | d(0) "
                        + ", ".join(f"{x:.3g}" for x in row["section_start"].values()) + " | d(t) - d(0) "
                        + ", ".join(f"{x:.3g}" for x in row["section_change"].values()))
        ratio = pair.a["column_air"][0] / pair.b["column_air"][0] - 1.0
        share = 100 * pair.area[np.abs(ratio) > AIR_DIFFERENCE].sum() / pair.area.sum()
        row = {"air_ratio_rms": C.weighted_rms(ratio, pair.area), "min": float(ratio.min()),
               "max": float(ratio.max()),
               "share_percent": float(share), "correlation": C.weighted_correlation(start, ratio, pair.area)}
        report.data.setdefault("table3", {})[f"{tracer}|air"] = row
        report.line(f"  {tracer:12s} t = 0: column dry air A/B - 1 has RMS {row['air_ratio_rms']:.4f}, range "
                    f"{row['min']:+.3f} to {row['max']:+.3f}, "
                    f"beyond {AIR_DIFFERENCE:g} on {share:.1f} % of the area; correlation with d(0) "
                    f"{row['correlation']:.2f}")


def location_table(pair, times, report):
    report.line(f"\nTABLE 4  RMS of the column-mean difference by latitude band, and the {LARGEST} largest cells "
                f"(lat, lon: A - B, B)")
    for tracer in pair.tracers:
        for time in filled(tracer, times):
            a, b = pair.columns(tracer, time)
            d = a - b
            bands = {f"{s}..{n}": C.weighted_rms(d[m], pair.area[m]) for s, n in LATITUDE_BANDS
                     for m in [(pair.lat >= s) & (pair.lat < n)]}
            largest = [(float(pair.lat.flat[i]), float(pair.lon.flat[i]), float(d.flat[i]), float(b.flat[i]))
                       for i in np.argsort(-np.abs(d), axis=None)[:LARGEST]]
            report.data.setdefault("table4", {})[f"{tracer}|{time}"] = {"bands": bands, "largest": largest}
            report.line(f"  {tracer:12s}{time:>6s} " + ", ".join(f"{k} {x:.3g}" for k, x in bands.items()) + " | "
                        + "; ".join(f"({x[0]:.1f}, {x[1]:.1f}: {x[2]:+.3g}, {x[3]:.4g})" for x in largest))


def scale_table(pair, times, report):
    report.line("\nTABLE 5  RMS of the column-mean difference after averaging over n x n cells (weights: column "
                "air mass), and share of n = 1")
    for tracer in pair.tracers:
        for time in [t for t in filled(tracer, times) if t != "mean"]:
            i = pair.index(time)
            a, b = pair.columns(tracer, time)
            rms = {}
            for n in BLOCKS:
                ma, _ = C.block_mean(a, pair.a["column_air"][i] * pair.area, n)
                mb, _ = C.block_mean(b, pair.b["column_air"][i] * pair.area, n)
                _, area = C.block_mean(pair.area, pair.area, n)
                rms[n] = C.weighted_rms(ma - mb, area)
            if rms[1] == 0:          # the same run in two vertical representations
                continue
            report.data.setdefault("table5", {})[f"{tracer}|{time}"] = rms
            report.line(f"  {tracer:12s}{time:>5s} h  "
                        + "  ".join(f"n={n} {x:.3g} ({100 * x / rms[1]:.0f} %)" for n, x in rms.items()))


def draw(pair, tracer, time, labels, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    unit, name = C.UNITS[tracer][1:]
    step = 0.5
    lon, lat = np.arange(-180, 180 + step, step), np.arange(-90, 90 + step, step)
    grid = np.meshgrid(lon[:-1] + step / 2, lat[:-1] + step / 2)
    _, nearest = C.cKDTree(C.unit_vectors(pair.lon.ravel(), pair.lat.ravel())).query(C.unit_vectors(*grid))
    top = SECTION_TOP_HPA.get(tracer, 1.0)
    edges = np.maximum(C.SECTION_EDGES_HPA, C.SECTION_EDGES_HPA[1] / 2)          # finite on a log axis
    a, b = pair.columns(tracer, time)
    sa, sb, _ = pair.sections(tracer, time)
    shown = MID_HPA >= top
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    pages = ((a, b, lon, lat, True), (sa, sb, C.SECTION_LAT_EDGES, edges, False))
    for row, (pa, pb, x, y, sampled) in enumerate(pages):
        values = np.concatenate([(p if sampled else p[shown]).ravel() for p in (pa, pb)])
        low, high = np.nanpercentile(values, [0.5, 99.5])
        limit = np.nanpercentile(np.abs((pa - pb) if sampled else (pa - pb)[shown]), 99.5)
        for column, (field, title, style) in enumerate((
                (pa, labels[0], dict(vmin=low, vmax=high)), (pb, labels[1], dict(vmin=low, vmax=high)),
                (pa - pb, " - ".join(labels), dict(vmin=-limit, vmax=limit, cmap="RdBu_r")))):
            panel = ax[row, column]
            image = panel.pcolormesh(x, y, field.ravel()[nearest] if sampled else np.ma.masked_invalid(field),
                                     **style)
            panel.set_title(f"{title}: {name} [{unit}], " + ("column mean" if sampled else "zonal mean")
                            + (", time mean" if time == "mean" else f", {time} h"), fontsize=10)
            fig.colorbar(image, ax=panel, orientation="horizontal", shrink=0.8, extend="both")
            if not sampled:
                panel.set(yscale="log", ylim=(C.SECTION_EDGES_HPA[-1], top), ylabel="dry-air pressure [hPa]",
                          facecolor="0.8")
    fig.savefig(os.path.join(folder, f"{tracer}_{time}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--times", nargs="+", default=["0", "24", "72", "120", "mean"])
    ap.add_argument("--figures")
    args = ap.parse_args()
    pair, report = Pair(args.a, args.b), C.Report()
    report.data["A"], report.data["B"] = (os.path.basename(p) for p in (args.a, args.b))
    report.line(f"A = {args.labels[0]} ({pair.a['layers']} layers), B = {args.labels[1]} ({pair.b['layers']} layers"
                + (", aggregated onto the reference layers" if pair.b["aggregated"] else "")
                + f"), {len(pair.hours)} snapshots")
    for table in (statistics_table, box_table, initial_table, location_table, scale_table):
        table(pair, args.times, report)
    report.save(args.out)
    if args.figures:
        os.makedirs(args.figures, exist_ok=True)
        for tracer in pair.tracers:
            for time in filled(tracer, args.times):
                draw(pair, tracer, time, args.labels, args.figures)


if __name__ == "__main__":
    main()
