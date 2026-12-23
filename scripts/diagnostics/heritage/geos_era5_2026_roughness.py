#!/usr/bin/env python3
"""Grid-scale roughness ("fingering") of C180 L72 runs that differ only in their met binaries.
Sections 3 and 4 of the developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md.

  python3 -I scripts/diagnostics/heritage/geos_era5_2026_roughness.py <out prefix> \
      --run E=<era5.nc> --run G=<geosit.nc> --run M=<merra2.nc> --run B=<pre-fix 1-day.nc> \
      --run J=<June 2026 GEOS-IT.nc> [--tracers co2_natural logp] [--hours 24 120] [--figures <dir>]

The first run is the reference of every ratio; a run is left out where it has no such tracer or
snapshot. Labels in the note: E = ERA5, G = GEOS-IT, M = MERRA-2, B = GEOS-IT before the face
correction (current code otherwise), J = GEOS-IT run of June 2026 with older code.

Measure: R = RMS of (f - mean of the four neighbours) over the cells of a latitude region, per
model layer, cells unweighted. Panel edge rows are left out except in table 4, which uses the
neighbours across panels. "Pooled" = RMS over all cells of several layers together.

Output: <out prefix>.txt and .json with
  1 R of selected layers and bands, 80-30 S, ratios to the reference, and the largest change of
    a ratio when cells are weighted by area
  2 the same ratios for every layer in three latitude regions, and their range over SPAN_LAYERS
  3 share of each layer in the pooled mean square of a band (which layers decide a band value)
  4 panel edge row against rows 2-10
  5 local comparison in 15 x 15 cell windows, layer LOCAL_LAYER, 80-30 S: percentiles of the
    ratio and share of cells where one run is more than HOT_RATIO times as rough as another
  6 time course of the ratio in single layers, three latitude regions, snapshots matched by hour
  7 layer groups outside 80-30 S or at the surface where GEOS-IT is the roughest
  8 three measures of excess structure, 80-30 S: spectral amplitude by wavelength, grid-scale over
    large-scale gradient, and correlation of the grid-scale field with that of the reference
  9 the first three runs, 80-30 S: RMS of the part of the grid-scale field that a run shares with
    neither of the other two, over the RMS of the reference
 10 share of the grid-scale variance that stays in place from STEADY_FROM on, 80-30 S
Figures (--figures): roughness_ratio_profiles.png (table 2) and zoom_k37.png (one window of the
south-polar panel at native resolution).
"""
import argparse
import itertools
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import uniform_filter

import geos_era5_2026_common as C

TABLE_LAYERS = [31, 34, 37, 40, 42]            # 1-based: 31, 52, 85, 139, 193 hPa
SPAN_LAYERS = (31, 42)                         # first and last layer of the range quoted in the note
LOCAL_LAYER = 42
SHOWN_BANDS = ["stratosphere k1-36", "UTLS k37-44"]
EDGE_ROWS = (2, 10)                            # rows compared with the edge row
HOT_RATIO = 2.0
PERCENTILES = (1, 5, 50, 95, 99)
COURSE_LAYERS = [31, 34, 37, 40, 41, 42, 43, 44]
COURSE_HOURS = [3, 6, 9, 12, 15, 18, 21, 24, 48, 72, 96, 120]
SPREAD_FROM = 24.0                             # hours; range of the ratio over all later snapshots
STEADY_LAYERS, STEADY_FROM = [34, 37, 40], 24.0
SEGMENT = 64                                   # cells; rows and columns for the spectra
SEGMENT_MARGIN, SEGMENT_STEP, LINE_STEP = 2, 28, 2     # five segments that reach both margins
WAVELENGTHS = {"2-2.5": (0.4, 0.51), "2.5-3.3": (0.3, 0.4), "3.3-4": (0.25, 0.3), "4-6": (1 / 6, 0.25),
               "6-10": (0.1, 1 / 6), "10-20": (0.05, 0.1)}      # cells: (lower, upper] cycles per cell
SMOOTH = 9                                     # cells; window of the large-scale field
GRADIENT_MARGIN = 6                            # cells left out at the panel edges
TOP_SHARES = 3
GROUPS = {"p < 3 hPa (k1-19)": (range(1, 20), ("30S-30N", "30-80N", "80-30S")),
          "5-10 hPa (k22-24)": (range(22, 25), ("30S-30N",)),
          "85-100 hPa (k37-38)": (range(37, 39), ("30S-30N",)),
          "lowest three layers (k70-72)": (range(70, 73), ("80-30S",))}
ZOOM = dict(layer=37, panel=5, j0=79, i0=120, size=60)   # where run B is roughest at 24 h
ZOOM_HOUR = 24.0


def analyse(run, tracer, hour, table):
    """All roughness profiles of one snapshot."""
    t = run.frame(hour)
    f = run.field(tracer, t)
    lap = C.laplacian(f)
    out = {name: C.layer_rms(lap, C.region_mask(run.lat, name)) for name in C.REGIONS}
    everywhere, distance = C.sphere_laplacian(f, table), C.edge_distance()
    region = C.lat_band(run.lat, *C.REGIONS[C.MAIN_REGION])
    out["edge row"] = C.layer_rms(everywhere, region & (distance == 0))
    out["inner rows"] = C.layer_rms(everywhere, region & (distance >= EDGE_ROWS[0]) & (distance <= EDGE_ROWS[1]))
    main_cells = C.region_mask(run.lat, C.MAIN_REGION)
    area = C.interior(run.area)[main_cells]
    out["area weighted"] = np.sqrt((lap[:, main_cells] ** 2 @ area) / area.sum())
    out["local"] = C.local_mean_square(f[LOCAL_LAYER - 1])
    out["grid scale"] = {k: lap[k - 1][main_cells] for k in TABLE_LAYERS}
    out["spectrum"] = {k: spectral_power(f[k - 1], region) for k in TABLE_LAYERS}
    out["gradient ratio"] = {k: gradient_ratio(f[k - 1], region) for k in TABLE_LAYERS}
    return out


def unshared(fields):
    """RMS of the part of each of three fields {label: cells} that is shared with neither of the
    other two, from their covariances (triple collocation)."""
    covariance, rows = np.cov(np.stack(list(fields.values()))), {}
    for n, label in enumerate(fields):
        p, q = (i for i in range(3) if i != n)
        shared = covariance[n, p] * covariance[n, q] / covariance[p, q]
        rows[label] = float(np.sqrt(max(covariance[n, n] - shared, 0.0)))
    return rows


def spectral_power(f, region):
    """Power per wavelength band of detrended, Hann-tapered rows and columns inside the region."""
    lines = []
    starts = range(SEGMENT_MARGIN, C.NC - SEGMENT_MARGIN - SEGMENT + 1, SEGMENT_STEP)
    assert starts[-1] + SEGMENT == C.NC - SEGMENT_MARGIN, "the segments leave out part of the panel"
    for field, mask in ((f, region), (f.swapaxes(1, 2), region.swapaxes(1, 2))):
        for start in starts:
            cut = slice(start, start + SEGMENT)
            rows_ = slice(SEGMENT_MARGIN, C.NC - SEGMENT_MARGIN, LINE_STEP)
            inside = mask[:, rows_, cut].all(-1)
            lines.append(field[:, rows_, cut][inside])
    lines = np.concatenate(lines)
    x = np.arange(SEGMENT) - (SEGMENT - 1) / 2
    lines = lines - lines.mean(1, keepdims=True)
    lines = lines - (lines @ x)[:, None] / (x @ x) * x
    power = (np.abs(np.fft.rfft(lines * np.hanning(SEGMENT), axis=1)) ** 2).mean(0)
    frequency = np.fft.rfftfreq(SEGMENT)
    return np.array([power[(frequency > low) & (frequency <= high)].sum() for low, high in WAVELENGTHS.values()])


def gradient_ratio(f, region):
    """Median of |f - mean of 4 neighbours| over the gradient per cell of the smoothed field."""
    smooth = uniform_filter(f, (0, SMOOTH, SMOOTH))
    dx = 0.5 * (smooth[:, 1:-1, 2:] - smooth[:, 1:-1, :-2])
    dy = 0.5 * (smooth[:, 2:, 1:-1] - smooth[:, :-2, 1:-1])
    cells = np.zeros(region.shape, bool)
    cells[:, GRADIENT_MARGIN:-GRADIENT_MARGIN, GRADIENT_MARGIN:-GRADIENT_MARGIN] = True
    cells = C.interior(cells & region)
    return float(np.median(np.abs(C.laplacian(f))[cells] / np.hypot(dx, dy)[cells]))


def rows():
    """(name, layer indices) of the lines of tables 1 and 4."""
    named = [(f"k{k} ({C.L72_MID_HPA[k - 1]:.0f} hPa)", [k - 1]) for k in TABLE_LAYERS]
    return named + [(name + " pooled", C.BANDS[name]) for name in SHOWN_BANDS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=FILE")
    ap.add_argument("--tracers", nargs="+", default=["co2_natural", "logp"])
    ap.add_argument("--hours", nargs="+", type=float, default=[24.0, 120.0])
    ap.add_argument("--figures")
    args = ap.parse_args()
    runs = C.parse_runs(args.run)
    ref = next(iter(runs))
    same_hours = {label: [runs[ref].at(h) for h in run.hours] for label, run in runs.items()}
    table = C.neighbours(runs[ref])
    P = {}
    for label, run in runs.items():
        for tracer in [t for t in args.tracers if t in run.tracers]:
            for hour in args.hours:
                if run.frame(hour) is not None:
                    P[label, tracer, hour] = analyse(run, tracer, hour, table)
    present = lambda tracer, hour: [l for l in runs if (l, tracer, hour) in P]
    report, J = C.Report(), {}
    report.data = J
    J["runs"] = {label: run.names for label, run in runs.items()}
    cases = [(tracer, hour) for tracer in args.tracers for hour in args.hours]

    report.line(f"TABLE 1  roughness R, {C.MAIN_REGION}, off the panel edges [mol/mol], and ratio to {ref}")
    for tracer, hour in cases:
        labels = present(tracer, hour)
        report.line(f"{tracer}, {hour:.0f} h   " + "".join(f"{l:>11s}" for l in labels)
                    + "".join(f"{l + '/' + ref:>7s}" for l in labels[1:]))
        for name, layers in rows():
            value = {l: C.pooled(P[l, tracer, hour][C.MAIN_REGION], layers) for l in labels}
            J.setdefault("table1", {})[f"{tracer}|{hour:.0f}|{name}"] = value
            report.line(f"  {name:28s}" + "".join(f"{value[l]:11.3e}" for l in labels)
                        + "".join(f"{value[l] / value[ref]:7.2f}" for l in labels[1:]))
        change = {}
        for l in labels[1:]:
            a, b = P[l, tracer, hour], P[ref, tracer, hour]
            index = np.array(TABLE_LAYERS) - 1
            ratios = [(a[weights] / b[weights])[index] for weights in ("area weighted", C.MAIN_REGION)]
            change[l] = float(np.abs(ratios[0] - ratios[1]).max())
        J.setdefault("area weighting", {})[f"{tracer}|{hour:.0f}"] = change
        report.line("  largest change of a single-layer ratio with area weights: "
                    + ", ".join(f"{l} {x:.2f}" for l, x in change.items()))

    report.line(f"\nTABLE 2  ratio of R to {ref}, every layer (pressure at 1000 hPa surface pressure)")
    for tracer in args.tracers:
        for region in C.REGIONS:
            columns = {f"{l}/{ref} {h:.0f}h": P[l, tracer, h][region] / P[ref, tracer, h][region]
                       for h in args.hours for l in present(tracer, h)[1:]}
            J.setdefault("table2", {})[f"{tracer}|{region}"] = {c: x.tolist() for c, x in columns.items()}
            report.line(f"{tracer}, {region}\n    k    p[hPa]" + "".join(f"{c:>10s}" for c in columns))
            for k in range(runs[ref].nlev):
                report.line(f"  {k + 1:3d} {C.L72_MID_HPA[k]:9.3f}"
                            + "".join(f"{x[k]:10.2f}" for x in columns.values()))
            span = {c: x[SPAN_LAYERS[0] - 1:SPAN_LAYERS[1]] for c, x in columns.items()}
            J.setdefault("span", {})[f"{tracer}|{region}"] = {c: [float(x.min()), float(x.max())]
                                                              for c, x in span.items()}
            report.line(f"  range over k{SPAN_LAYERS[0]}-{SPAN_LAYERS[1]}: "
                        + ", ".join(f"{c} {x.min():.2f}-{x.max():.2f}" for c, x in span.items()))

    report.line(f"\nTABLE 3  the {TOP_SHARES} layers with the largest share of a band's pooled mean square, "
                f"{C.MAIN_REGION}")
    for tracer, hour in cases:
        for band in SHOWN_BANDS:
            text = []
            for l in present(tracer, hour):
                square = P[l, tracer, hour][C.MAIN_REGION][C.BANDS[band]] ** 2
                share = square / square.sum()
                top = np.argsort(-share)[:TOP_SHARES]
                J.setdefault("table3", {})[f"{tracer}|{hour:.0f}|{band}|{l}"] = {
                    f"k{C.BANDS[band][i] + 1}": float(share[i]) for i in top}
                text.append(f"{l}: " + ", ".join(f"k{C.BANDS[band][i] + 1} {100 * share[i]:.0f} %" for i in top)
                            + f" (sum {100 * share[top].sum():.0f} %)")
            report.line(f"  {tracer} {hour:.0f} h {band}: " + "; ".join(text))

    report.line(f"\nTABLE 4  edge row / rows {EDGE_ROWS[0]}-{EDGE_ROWS[1]}, {C.MAIN_REGION}, neighbours across panels")
    for hour in args.hours:
        collect = {}
        for tracer in args.tracers:
            for name, layers in rows():
                value = {l: C.pooled(P[l, tracer, hour]["edge row"], layers)
                         / C.pooled(P[l, tracer, hour]["inner rows"], layers) for l in present(tracer, hour)}
                J.setdefault("table4", {})[f"{tracer}|{hour:.0f}|{name}"] = value
                for l, x in value.items():
                    collect.setdefault(l, []).append(x)
                report.line(f"  {tracer:12s} {hour:4.0f} h {name:28s} "
                            + "  ".join(f"{l} {x:.2f}" for l, x in value.items()))
        report.line(f"  range at {hour:.0f} h: "
                    + ", ".join(f"{l} {min(x):.2f}-{max(x):.2f}" for l, x in collect.items()))

    side = C.LOCAL_WINDOW
    report.line(f"\nTABLE 5  local ratio in {side} x {side} cell windows, {C.MAIN_REGION}, k{LOCAL_LAYER} "
                f"({C.L72_MID_HPA[LOCAL_LAYER - 1]:.0f} hPa): percentiles {PERCENTILES} and share of cells with "
                f"ratio > {HOT_RATIO:g}")
    region = C.region_mask(runs[ref].lat, C.MAIN_REGION)
    for tracer, hour in cases:
        labels = present(tracer, hour)
        for top, bottom in [(l, ref) for l in labels[1:]] + [(ref, l) for l in labels[1:]]:
            ratio = np.sqrt(P[top, tracer, hour]["local"] / P[bottom, tracer, hour]["local"])[region]
            share = 100 * float(np.mean(ratio > HOT_RATIO))
            q = np.percentile(ratio, PERCENTILES)
            J.setdefault("table5", {})[f"{tracer}|{hour:.0f}|{top}/{bottom}"] = {"percentiles": q.tolist(),
                                                                                 "share_hot_percent": share}
            report.line(f"  {tracer:12s} {hour:4.0f} h {top}/{bottom}  " + " ".join(f"{x:5.2f}" for x in q)
                        + f"   {share:5.1f} %")

    report.line(f"\nTABLE 6  time course of the ratio to {ref}; range over the snapshots after {SPREAD_FROM:.0f} h")
    layers, steady = np.array(COURSE_LAYERS) - 1, []
    masks = [C.region_mask(runs[ref].lat, name) for name in C.REGIONS]
    for tracer in args.tracers:
        course = {}                                               # run -> (time, latitude region, layer)
        for l, run in runs.items():
            if tracer in run.tracers:
                rows_, series = [], []
                for t, hour in enumerate(run.hours):
                    lap = C.laplacian(run.field(tracer, t)[layers])
                    rows_.append([C.layer_rms(lap, mask) for mask in masks])
                    if hour >= STEADY_FROM:
                        series.append(lap[[COURSE_LAYERS.index(k) for k in STEADY_LAYERS]][:, region])
                course[l] = np.array(rows_)
                if run.hours[-1] - STEADY_FROM > C.STEADY_LAG_HOURS:
                    series, late = np.array(series), run.hours[run.hours >= STEADY_FROM]
                    steady.append((tracer, l, {f"k{k}": C.steady_share(series[:, n], late)
                                               for n, k in enumerate(STEADY_LAYERS)}))
        for l in list(course)[1:]:
            ratio = course[l] / course[ref][same_hours[l]]
            for (r, name), (n, k) in itertools.product(enumerate(C.REGIONS), enumerate(COURSE_LAYERS)):
                value = {f"{h}": float(ratio[runs[l].at(h), r, n]) for h in COURSE_HOURS if h <= runs[l].hours[-1]}
                late = ratio[runs[l].hours > SPREAD_FROM, r, n]
                spread = [float(late.min()), float(late.max())] if len(late) else None
                J.setdefault("table6", {})[f"{tracer}|{name}|{l}/{ref}|k{k}"] = {"hours": value, "range": spread}
                report.line(f"  {tracer:12s} {name:8s} {l}/{ref} k{k} ({C.L72_MID_HPA[k - 1]:.0f} hPa)  "
                            + " ".join(f"{h}h {x:.2f}" for h, x in value.items())
                            + (f"  range {spread[0]:.2f}-{spread[1]:.2f}" if spread else ""))

    report.line(f"\nTABLE 7  layer groups: pooled ratio to {ref} [range over the layers]")
    for group, (layers, regions) in GROUPS.items():
        index = np.array(layers) - 1
        for tracer, hour in cases:
            for region in regions:
                text = []
                for l in present(tracer, hour)[1:]:
                    a, b = P[l, tracer, hour][region], P[ref, tracer, hour][region]
                    value = (C.pooled(a, index) / C.pooled(b, index), (a / b)[index].min(), (a / b)[index].max())
                    J.setdefault("table7", {})[f"{group}|{tracer}|{hour:.0f}|{region}|{l}/{ref}"] = value
                    text.append(f"{l}/{ref} {value[0]:.2f} [{value[1]:.2f}-{value[2]:.2f}]")
                report.line(f"  {group:30s} {tracer:12s} {hour:4.0f} h {region:8s} " + "  ".join(text))

    report.line(f"\nTABLE 8  excess structure, {C.MAIN_REGION}: spectral amplitude over that of {ref} by "
                f"wavelength [cells] {list(WAVELENGTHS)}; "
                f"median grid-scale over large-scale gradient; correlation of the grid-scale field with {ref}")
    for tracer, hour in cases:
        for k in TABLE_LAYERS:
            for l in present(tracer, hour):
                a, b = P[l, tracer, hour], P[ref, tracer, hour]
                value = {"amplitude": np.sqrt(a["spectrum"][k] / b["spectrum"][k]).tolist(),
                         "gradient": a["gradient ratio"][k],
                         "correlation": float(np.corrcoef(a["grid scale"][k], b["grid scale"][k])[0, 1])}
                J.setdefault("table8", {})[f"{tracer}|{hour:.0f}|{l}|k{k}"] = value
                report.line(f"  {tracer:12s} {hour:4.0f} h k{k} ({C.L72_MID_HPA[k - 1]:.0f} hPa) {l}  "
                            + " ".join(f"{x:5.2f}" for x in value["amplitude"])
                            + f"   {value['gradient']:.2f}   {value['correlation']:+.2f}")

    report.line(f"\nTABLE 9  RMS of the grid-scale field shared with neither of the other two runs, over the RMS of "
                f"{ref}, {C.MAIN_REGION}")
    for tracer, hour in cases:
        three = present(tracer, hour)[:3]
        for k in TABLE_LAYERS if len(three) == 3 else ():
            fields = {l: P[l, tracer, hour]["grid scale"][k] for l in three}
            value = {l: x / float(np.std(fields[ref])) for l, x in unshared(fields).items()}
            J.setdefault("table9", {})[f"{tracer}|{hour:.0f}|k{k}"] = value
            report.line(f"  {tracer:12s} {hour:4.0f} h k{k} ({C.L72_MID_HPA[k - 1]:.0f} hPa)  "
                        + "  ".join(f"{l} {x:.2f}" for l, x in value.items()))

    report.line(f"\nTABLE 10  steady share of the grid-scale variance from {STEADY_FROM:.0f} h on, {C.MAIN_REGION}")
    for tracer, l, value in steady:
        J.setdefault("table10", {})[f"{tracer}|{l}"] = value
        report.line(f"  {tracer:12s} {l}  " + "  ".join(f"{k} {x:+.3f}" for k, x in value.items()))
    report.save(args.out)
    if args.figures:
        os.makedirs(args.figures, exist_ok=True)
        draw_profiles(J["table2"], args.tracers, ref, args.figures)
        draw_zoom(runs, table, args.figures)


def draw_profiles(ratios, tracers, ref, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(C.REGIONS), len(tracers), figsize=(6.5 * len(tracers), 16), sharey=True,
                           squeeze=False)
    colors, styles = {}, {}                # one colour per run, one line style per hour
    for column, tracer in enumerate(tracers):
        for row, region in enumerate(C.REGIONS):
            a = ax[row, column]
            for name, ratio in ratios[f"{tracer}|{region}"].items():
                run, hour = name.split()
                color = colors.setdefault(run, f"C{len(colors)}")
                a.plot(ratio, C.L72_MID_HPA[:len(ratio)], label=name, color=color,
                       ls=styles.setdefault(hour, "--" if styles else "-"))
            a.axvline(1, color="gray", lw=1)
            for p in (C.STRATOSPHERE_BOTTOM_HPA, C.UTLS_BOTTOM_HPA):
                a.axhline(p, color="gray", ls=":", lw=0.9)
            a.set(yscale="log", ylim=(1000, C.L72_MID_HPA[0]), title=f"{tracer}, {region}",
                  xlabel=f"grid-scale roughness, ratio to {ref} at the same time")
            a.set_xlim(left=0)
            a.grid(alpha=0.3)
        ax[0, column].legend(fontsize=8)
    for a in ax[:, 0]:
        a.set_ylabel("layer pressure at 1000 hPa surface pressure [hPa]")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "roughness_ratio_profiles.png"), dpi=110)


def draw_zoom(runs, table, folder):
    import matplotlib.pyplot as plt
    k, panel, size = ZOOM["layer"] - 1, ZOOM["panel"], ZOOM["size"]
    window = (panel, slice(ZOOM["j0"], ZOOM["j0"] + size), slice(ZOOM["i0"], ZOOM["i0"] + size))
    maps = {}
    for label, run in runs.items():
        t = run.frame(ZOOM_HOUR)
        if t is not None:
            f = run.field("co2_natural", t)[k:k + 1] * 1e6
            maps[label] = (f[0][window] - f[0][window].mean(), np.abs(C.sphere_laplacian(f, table))[0][window])
    fig, ax = plt.subplots(2, len(maps), figsize=(5 * len(maps), 9), squeeze=False)
    limit = [np.percentile(np.abs([m[i] for m in maps.values()]), 99) for i in (0, 1)]
    for column, (label, pair) in enumerate(maps.items()):
        for row, (x, cmap, low, what) in enumerate(zip(pair, ("RdBu_r", "magma_r"), (-limit[0], 0.0),
                                                       ("anomaly", "|f - mean of 4 neighbours|"))):
            image = ax[row, column].imshow(x, origin="lower", cmap=cmap, vmin=low, vmax=limit[row],
                                           interpolation="nearest")
            ax[row, column].set_title(f"{label}: natural CO2 {what} [ppm]\nk{k + 1}, {ZOOM_HOUR:.0f} h, RMS "
                                      f"{C.rms(x):.3f}", fontsize=9)
            fig.colorbar(image, ax=ax[row, column], shrink=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"zoom_k{k + 1}.png"), dpi=110)


if __name__ == "__main__":
    main()
