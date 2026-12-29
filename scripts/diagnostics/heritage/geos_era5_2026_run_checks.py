#!/usr/bin/env python3
"""Integrity of the runs behind the developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md
(sections 2 and 7): snapshots, finite values, air and tracer mass, and negative mole fractions.

  python3 -I scripts/diagnostics/heritage/geos_era5_2026_run_checks.py <out prefix> \
      --run G=<geosit.nc> --run "E=<dir>/era5_*.nc" [--processes 8] [--negatives rn222 co2_fossil]

The first run is the reference of the mass comparison. All masses are sums of mole fraction times
dry air mass over all cells; masses are only compared with each other, so no molar masses enter.

Output: <out prefix>.txt and .json with, per run, the total air mass, its largest relative change and
the number of non-finite and negative values over all snapshots; the global air and tracer mass of
every run relative to the reference at the same hours; and, for the --negatives tracers at
NEGATIVE_HOURS, the negative mass
relative to the positive mass, its distribution over pressure layers, and the most negative value of
the run with the largest value among its eight horizontal neighbours.
"""
import argparse
import os
import sys
from multiprocessing import Pool

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import geos_era5_2026_common as C

NEGATIVE_HOURS = (3.0, 24.0, 120.0)
NEGATIVE_LAYERS_HPA = [(0, 100), (60, 100), (100, 300), (300, 700), (700, 900), (900, 1100)]

_runs = {}


def one(job):
    """Sums of one snapshot of one run."""
    spec, label, t, negatives = job
    if spec not in _runs:
        _runs[spec] = C.parse_runs([spec])[label]
    run = _runs[spec]
    m = run.air(t) * run.area
    out = {"air": float(m.sum()), "nonfinite": int((~np.isfinite(m)).sum()), "tracers": {}, "negatives": {}}
    for name in run.tracers:
        x = run.field(name, t)
        out["nonfinite"] += int((~np.isfinite(x)).sum())
        mass = x * m
        negative = x < 0
        lost, held = abs(mass[negative].sum()), mass[~negative].sum()
        share = float(lost / held) if held > 0 else 0.0
        out["tracers"][name] = {"mass": float(mass.sum()), "min": float(x.min()),
                                "negative_cells": int(negative.sum()),
                                "negative_mass": share}
        if name in negatives:
            out["negatives"][name] = {"lowest": lowest(x, run, t)}
        if name in negatives and run.hours[t] in NEGATIVE_HOURS:
            interface = np.cumsum(run.air(t), axis=0) * C.GRAVITY / 100
            p = interface - 0.5 * run.air(t) * C.GRAVITY / 100
            rows = {}
            for low, high in NEGATIVE_LAYERS_HPA:
                layer = (p >= low) & (p < high)
                rows[f"{low}-{high}"] = [float((negative & layer).sum() / negative.sum()),
                                         float(-mass[negative & layer].sum() / lost),
                                         float(-mass[negative & layer].sum() / mass[~negative & layer].sum()),
                                         lowest(np.where(layer, x, 0.0), run, t)]
            out["negatives"][name].update(cells=float(negative.mean()), layers=rows)
    return out


def lowest(x, run, t):
    """Where the smallest value of a snapshot is, and the largest value next to it in the layer."""
    k, p, j, i = np.unravel_index(np.argmin(x), x.shape)
    around = x[k, p, max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
    return {"value": float(x[k, p, j, i]), "largest_neighbour": float(around.max()), "hour": float(run.hours[t]),
            "layer_above_ground": int(len(x) - k), "lat": float(run.lat[p, j, i]), "lon": float(run.lon[p, j, i])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=FILE")
    ap.add_argument("--negatives", nargs="*", default=[])
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    runs, report = C.parse_runs(args.run), C.Report()
    ref = next(iter(runs))
    same_hours = {label: [runs[ref].at(h) for h in run.hours] for label, run in runs.items()}
    sums = {}
    with Pool(args.processes) as pool:
        for spec, (label, run) in zip(args.run, runs.items()):
            sums[label] = pool.map(one, [(spec, label, t, args.negatives) for t in range(len(run.hours))],
                                   chunksize=1)
    for label, run in runs.items():
        air = np.array([s["air"] for s in sums[label]])
        tracers = {name: [s["tracers"][name] for s in sums[label]] for name in run.tracers}
        J = report.data[label] = {
            "files": run.names, "snapshots": len(run.hours), "hours": [run.hours[0], run.hours[-1]],
            "layers": run.nlev,
            "air_mass_kg": float(air[0]), "air_mass_drift": float(np.abs(air / air[0] - 1).max()),
            "air_against_reference": float(air[0] / sums[ref][same_hours[label][0]]["air"] - 1),
            "nonfinite": sum(s["nonfinite"] for s in sums[label]), "tracers": {}}
        report.line(f"{label}: {J['snapshots']} snapshots {run.hours[0]:.0f}-{run.hours[-1]:.0f} h, {run.nlev} "
                    f"layers, dry air {air[0]:.6e} kg "
                    f"({J['air_against_reference']:+.1e} against {ref}), "
                    f"largest relative change {J['air_mass_drift']:.1e}, non-finite values {J['nonfinite']}")
        for name, rows in tracers.items():
            mass = np.array([r["mass"] for r in rows])
            row = {"mass": mass.tolist(), "min": min(r["min"] for r in rows),
                   **{key: max(r[key] for r in rows) for key in ("negative_cells", "negative_mass")}}
            text = ""
            if name in report.data[ref]["tracers"]:
                other = np.array(report.data[ref]["tracers"][name]["mass"])[same_hours[label]]
                row["mass_against_reference"] = float(np.abs(np.divide(mass, other, out=np.ones_like(mass),
                                                                       where=other != 0) - 1).max())
                text = f", global mass against {ref} within {row['mass_against_reference']:.1e}"
            J["tracers"][name] = row
            report.line(f"  {name:12s} min {row['min']:.3e}; negative cells at most {row['negative_cells']} of "
                        f"{run.nlev * run.area.size}; "
                        f"negative/positive mass at most {row['negative_mass']:.1e}{text}")
        for name in args.negatives:
            worst = min((x["negatives"][name]["lowest"] for x in sums[label]), key=lambda v: v["value"])
            J.setdefault("lowest", {})[name] = worst
            report.line(f"  {name}: lowest value {worst['value']:.3e} at {worst['hour']:.0f} h, {worst['lat']:.1f} "
                        f"N {worst['lon']:.1f} E, layer {worst['layer_above_ground']} "
                        f"from the ground; largest of its 8 neighbours {worst['largest_neighbour']:.3e}")
            for t, hour in enumerate(run.hours):
                if hour in NEGATIVE_HOURS:
                    x = sums[label][t]["negatives"][name]
                    J.setdefault("negatives", {})[f"{name}|{hour:.0f}"] = x
                    report.line(f"  {name} {hour:.0f} h: {100 * x['cells']:.1f} % of cells negative; share of "
                                f"these cells, share of the negative mass (negative/positive mass; lowest value, "
                                f"latitude) by dry pressure [hPa]: "
                                + ", ".join(f"{layer} {100 * n:.0f} %, {100 * a:.0f} % ({b:.1e}; {low['value']:.1e}, "
                                            f"{low['lat']:.0f} N)" for layer, (n, a, b, low) in x["layers"].items()))
    report.save(args.out)


if __name__ == "__main__":
    main()
