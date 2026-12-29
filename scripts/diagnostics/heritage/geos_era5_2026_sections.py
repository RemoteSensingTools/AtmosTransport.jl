#!/usr/bin/env python3
"""Column means and zonal-mean latitude-pressure sections of one run, all snapshots.
Input of geos_era5_2026_differences.py (sections 5 and 6 of the developer note
GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md).

  python3 -I scripts/diagnostics/heritage/geos_era5_2026_sections.py <out.npz> <run file or quoted pattern> \
      [--layers-of <reference run file>] [--tracers co2_natural ...] [--hours 0 120] [--processes 8]

--layers-of: before the binning in pressure every column is aggregated onto the layers of the
reference run (same cell and time; interfaces at the same fractions of the column's dry air
mass; tracer content and air mass conserved). Needed when the two runs have different layers
(section 6 of the note); column means do not depend on it.

Output arrays, per tracer T: cm_T (time, panel, j, i) dry-air column-mean mole fraction as
written by the model; sec_T (time, pressure layer, latitude bin) air-mass-weighted zonal mean;
and once per file sec_mass (kg), column_air (kg m-2), lat, lon, area, hours, and box (time,
tracer, box): means in the boxes of geos_era5_2026_common.py, taken on the run's own layers and
split exactly at the box edges, so they do not depend on --layers-of either.
On SAMPLE_COLUMNS random columns per snapshot the binning is repeated with an independent
np.interp implementation; the script stops if they differ by more than MAX_BINNING_ERROR.
"""
import argparse
import os
import sys
from multiprocessing import Pool

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import geos_era5_2026_common as C

TRACERS = ["co2_natural", "co2_fossil", "co2_total", "sf6", "rn222"]
SAMPLE_COLUMNS = 300
MAX_BINNING_ERROR = 1.0e-9     # relative to the largest layer content

_open = {}


def runs(paths, reference):
    """Runs of this worker process (NetCDF handles are not shared between processes)."""
    if not _open:
        _open["run"] = C.parse_runs([f"run={paths}"])["run"]
        _open["reference"] = C.parse_runs([f"r={reference}"])["r"] if reference else None
    return _open["run"], _open["reference"]


def independent_content(chi, m):
    """Tracer content per pressure layer, column by column with np.interp."""
    edges = C.SECTION_EDGES_HPA * 100
    out = np.empty((len(edges) - 1, m.shape[1]))
    for c in range(m.shape[1]):
        p = np.append(0.0, C.GRAVITY * np.cumsum(m[:, c]))
        out[:, c] = np.diff(np.interp(edges, p, np.append(0.0, np.cumsum(chi[:, c] * m[:, c]))))
    return out


def one(job):
    paths, reference, tracers, hour = job
    run, ref = runs(paths, reference)
    t = run.at(hour)
    m = run.air(t)
    out = {"column_air": m.sum(0).astype(np.float32)}
    chi = [run.field(name, t) for name in tracers]
    out["box"] = C.box_means(chi, m, run.lat, run.area)
    if ref is not None:
        chi, m = C.aggregate_layers(chi, m, ref.air(ref.at(hour)))
    binner = C.PressureBinner(m, run.lat, run.area)
    sample = np.random.default_rng(t).choice(run.lat.size, SAMPLE_COLUMNS, replace=False)
    for name, x in zip(tracers, chi):
        out[f"sec_{name}"], out["sec_mass"] = binner.section(x)
        out[f"cm_{name}"] = run.column_mean(name, t).astype(np.float32)
        flat = x.reshape(len(x), -1)
        fast = binner.cut.content(flat)[:, sample]
        slow = independent_content(flat[:, sample], m.reshape(len(m), -1)[:, sample])
        error = np.abs(fast - slow).max() / max(np.abs(slow).max(), 1e-300)
        assert error < MAX_BINNING_ERROR, (name, hour, error)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("run")
    ap.add_argument("--layers-of")
    ap.add_argument("--tracers", nargs="+", default=TRACERS)
    ap.add_argument("--hours", nargs="+", type=float)
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    run = C.parse_runs([f"run={args.run}"])["run"]
    hours = args.hours or list(run.hours)
    [run.at(h) for h in hours]                    # stops here when a snapshot is missing
    with Pool(args.processes) as pool:
        parts = pool.map(one, [(args.run, args.layers_of, args.tracers, h) for h in hours], chunksize=1)
    save = {key: np.stack([p[key] for p in parts]) for key in parts[0]}
    np.savez(args.out, hours=np.array(hours), lat=run.lat, lon=run.lon, area=run.area,
             tracers=np.array(args.tracers), layers=run.nlev, aggregated=bool(args.layers_of), **save)
    print(f"wrote {args.out}: {len(hours)} snapshots, {run.nlev} layers"
          + (", aggregated onto the reference layers" if args.layers_of else ""))


if __name__ == "__main__":
    main()
