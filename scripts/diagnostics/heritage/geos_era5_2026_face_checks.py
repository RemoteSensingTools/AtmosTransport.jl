#!/usr/bin/env python3
"""Which cell faces do the GEOS-IT mass fluxes MFXC/MFYC belong to? Three tests against data that
are not built from them, and one test of the preprocessing pipeline. Section 4 of the developer
note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md.

  GEOS_IT_ROOT=<GEOS-IT C180 archive> python3 -I scripts/diagnostics/heritage/geos_era5_2026_face_checks.py \
      <out prefix> --run G=<any C180 run of this grid, for coordinates and areas> \
      [--dates 20211201 20211203 20211205] [--cm west/south=<geosit cm.nc> east/north=<pre-fix cm.nc>]

Every test is made for both readings: MFXC(i, j), MFYC(i, j) on the west and south face of cell
(i, j), or on its east and north face.

  winds     flux predicted at the assumed face from the archived cell-centre winds U, V and layer
            thickness DELP; RMS(flux - prediction) / RMS(prediction), panel interiors
  omega     vertical motion implied by the fluxes at the 40 layers with constant interface
            pressure (B = 0) against archived OMEGA: correlation per layer
  column    column convergence minus the surface-pressure change [Pa/h]
  pipeline  `cm` of a binary against the vertical flux implied by the raw fluxes under the reading
            the binary was built with, day 1 of the dump. It tests that scaling, sign, level order
            and seams are carried through, not which reading is right. Where B = 0 the two agree for
            either reading. Below, `cm` also contains the column balance of the preprocessing: the
            column's residual (convergence minus surface-pressure change) is spread over the hybrid
            layers in proportion to their air mass. The second misfit has this term included.

omega, column and pipeline are given for cells off the panel edges, on west/south and on
east/north edge rows, and for the 24 corner cells. Cells are unweighted.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from netCDF4 import Dataset

import geos_era5_2026_common as C
import geos_flux_2026_colres as colres

EARTH_RADIUS = 6.371e6                     # m, radius of the model grid
FLUX_SECONDS = 450.0                       # dynamics step to which MFXC/MFYC belong
HOURS = 3                                  # averaging length of the archived U, V, OMEGA
RECORDS = (0, 2, 4, 6)                     # 3-hour records used per day
WIND_LAYERS = slice(0, len(C.L72_MID_HPA), 3)
WIND_MARGIN = slice(2, -2)
CONSTANT_LAYERS = 40                       # layers k1-40 have B = 0 on both interfaces
HYBRID_MIN_DB = 1.0e-6                     # smallest B increment of a hybrid layer, as in the preprocessing
PIPELINE_INTERFACES = [11, 21, 31, 38, 40, 41, 42, 43, 44, 45]      # 0 = model top
READINGS = ("west/south", "east/north")
N = C.NC


def cell_classes():
    """Name -> (panel, j, i) mask."""
    kind = np.zeros((N, N), int)
    kind[:, -1] = kind[-1, :] = 2
    kind[:, 0] = kind[0, :] = 1
    kind[::N - 1, ::N - 1] = 3
    names = ("interior", "west/south row", "east/north row", "corners")
    return {name: np.broadcast_to(kind == n, (6, N, N)) for n, name in enumerate(names)}


def convergence(fx, fy, reading):
    """Inflow minus outflow of every cell for fluxes (..., panel, j, i) on the assumed faces.
    The faces on the other side of a panel are those of the neighbouring panel (colres.EN)."""
    first = READINGS.index(reading)
    x, y = np.empty(fx.shape[:-1] + (N + 1,)), np.empty(fy.shape[:-2] + (N + 1, N))
    x[..., first:first + N], y[..., first:first + N, :] = fx, fy
    for (p, edge), (q, other, reverse) in colres.EN.items():
        t = np.arange(N)[::-1] if reverse else np.arange(N)
        if first == 0:             # east/north edge of p = west/south faces of q
            value = (fx[..., q, :, 0] if other == "W" else fy[..., q, 0, :])[..., t]
            if edge == "E":
                x[..., p, :, N] = value
            else:
                y[..., p, N, :] = value
        else:                      # west/south edge of q = east/north faces of p
            value = fx[..., p, :, N - 1] if edge == "E" else fy[..., p, N - 1, :]
            if other == "W":
                x[..., q, t, 0] = value
            else:
                y[..., q, 0, t] = value
    return x[..., :-1] - x[..., 1:] + y[..., :-1, :] - y[..., 1:, :]


class Sums:
    """Accumulates pairs (x, y) for correlation and RMS over several records."""

    def __init__(self):
        self.s = {}

    def add(self, key, x, y):
        x, y = x.ravel(), y.ravel()
        self.s[key] = self.s.get(key, 0) + np.array([x @ x, y @ y, x @ y, (x - y) @ (x - y), x.size])

    def correlation(self, key):
        xx, yy, xy, *_ = self.s[key]
        return xy / np.sqrt(xx * yy)

    def misfit(self, key):
        """RMS(x - y) / RMS(y)"""
        return np.sqrt(self.s[key][3] / self.s[key][1])

    def rms_difference(self, key):
        return np.sqrt(self.s[key][3] / self.s[key][4])

    def rms_y(self, key):
        return np.sqrt(self.s[key][1] / self.s[key][4])


def face_geometry(run):
    """Unit normals (towards +i, +j) and lengths of the west and of the south face of every cell."""
    corner = C.unit_vectors(run.corner_lon, run.corner_lat)
    centre = C.unit_vectors(run.lon, run.lat)

    def face(a, b):
        middle = a + b
        middle /= np.linalg.norm(middle, axis=-1, keepdims=True)
        normal = np.cross(b - a, middle)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        towards_cell = np.sign((normal * (centre - middle)).sum(-1, keepdims=True))
        return normal * towards_cell, 2 * EARTH_RADIUS * np.arcsin(np.linalg.norm(b - a, axis=-1) / 2)
    west = face(corner[:, :-1, :-1], corner[:, 1:, :-1])
    south = face(corner[:, :-1, :-1], corner[:, :-1, 1:])
    return west, south


def wind_test(sums, files, record, fx, fy, dp, geometry, run):
    """fx, fy, dp (layer, panel, j, i): 3-hour means. Predicted flux through a face: mean wind of the
    two cells that share it, times its length, the mean thickness and the dynamics step."""
    lon, lat = np.deg2rad(run.lon), np.deg2rad(run.lat)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    u, v = (files["A3dyn"][name][record].astype(float)[::-1][WIND_LAYERS] for name in ("U", "V"))
    layers = range(*WIND_LAYERS.indices(len(dp)))
    for n, k in enumerate(layers):
        wind = u[n][..., None] * east + v[n][..., None] * north
        for flux, axis, (normal, length) in ((fx[k], 2, geometry[0]), (fy[k], 1, geometry[1])):
            for reading, shift in zip(READINGS, (1, -1)):        # other cell at i-1 or i+1
                face_normal, face_length = (x if shift == 1 else np.roll(x, -1, axis) for x in (normal, length))
                pair = lambda x: 0.5 * (x + np.roll(x, shift, axis))
                predicted = (pair(wind) * face_normal).sum(-1) * pair(dp[k]) * face_length * FLUX_SECONDS
                inside = (slice(None), WIND_MARGIN, WIND_MARGIN)
                sums.add((reading, k), flux[inside], predicted[inside])


def archive_tests(run, dates, report):
    area, classes, geometry = run.area, cell_classes(), face_geometry(run)
    winds, motion, grid_scale, column = Sums(), Sums(), Sums(), Sums()
    for date in dates:
        files = {name: Dataset(f"{colres.IT}/{date}/GEOSIT.{date}.{name}.C180.nc")
                 for name in ("CTM_A1", "CTM_I1", "A3dyn")}
        for d in files.values():
            d.set_auto_mask(False)
        for record in RECORDS:
            hours = slice(HOURS * record, HOURS * (record + 1))
            fx, fy, dp = (files["CTM_A1"][name][hours].astype(float).mean(0)[::-1]
                          for name in ("MFXC", "MFYC", "DELP"))
            ps0, ps1 = (files["CTM_I1"]["PS"][HOURS * r].astype(float) * 100 for r in (record, record + 1))
            omega = files["A3dyn"]["OMEGA"][record].astype(float)[::-1]
            wind_test(winds, files, record, fx, fy, dp, geometry, run)
            for reading in READINGS:
                rate = convergence(fx, fy, reading) / FLUX_SECONDS / area             # Pa/s per layer
                interface = np.cumsum(rate, axis=0)                                   # below layer k
                layer = interface - 0.5 * rate
                for name, mask in classes.items():
                    column.add((reading, name), rate.sum(0)[mask] * 3600, (ps1 - ps0)[mask] / HOURS)
                    for k in range(CONSTANT_LAYERS):
                        motion.add((reading, name, k), layer[k][mask], omega[k][mask])
                for k in range(CONSTANT_LAYERS):
                    grid_scale.add((reading, k), C.laplacian(layer[k]), C.laplacian(omega[k]))
    J = report.data
    layers = range(*WIND_LAYERS.indices(len(C.L72_MID_HPA)))
    report.line(f"winds: RMS misfit / RMS of the predicted flux, panel interiors, {len(layers)} layers "
                f"({C.L72_MID_HPA[layers[0]]:.2f}-{C.L72_MID_HPA[layers[-1]]:.0f} hPa)")
    both = {r: np.array([winds.misfit((r, k)) for k in layers]) for r in READINGS}
    for r, x in both.items():
        J[f"winds|{r}"] = x.tolist()
        report.line(f"  {r}: {100 * x.min():.1f}-{100 * x.max():.1f} %")
    ratio = both[READINGS[1]] / both[READINGS[0]]
    report.line(f"  east/north over west/south, layer by layer: {ratio.min():.1f}-{ratio.max():.1f}")
    report.line(f"omega: range over the {CONSTANT_LAYERS} B = 0 layers of the correlation with archived OMEGA")
    for r in READINGS:
        for name in classes:
            x = [motion.correlation((r, name, k)) for k in range(CONSTANT_LAYERS)]
            J[f"omega|{r}|{name}"] = x
            report.line(f"  {r}, {name}: {min(x):.3f} to {max(x):.3f}")
        x = [grid_scale.correlation((r, k)) for k in range(CONSTANT_LAYERS)]
        J[f"omega|{r}|grid scale"] = x
        report.line(f"  {r}, grid scale, off the edges: {min(x):.3f} to {max(x):.3f}")
    report.line("column: RMS(convergence - surface-pressure change) [Pa/h] (RMS of the pressure change; "
                "correlation)")
    for r in READINGS:
        for name in classes:
            row = [column.rms_difference((r, name)), column.rms_y((r, name)), column.correlation((r, name))]
            J[f"column|{r}|{name}"] = row
            report.line(f"  {r}, {name}: {row[0]:.1f} ({row[1]:.1f}; {row[2]:.2f})")


def pipeline_test(run, dumps, report):
    """Day 1 of each dump against the raw fluxes read the way the binary was built, without and
    with the column balance."""
    a, b = colres.l72_coefficients()
    top = int(np.flatnonzero(np.diff(b) >= HYBRID_MIN_DB)[0])        # interface above the first hybrid layer
    column = lambda ps: a[:, None, None, None] + b[:, None, None, None] * ps
    classes, sums = cell_classes(), Sums()
    for reading, path in dumps.items():
        with Dataset(path) as d:
            d.set_auto_mask(False)
            date = d.start_date
            for record in range(24 // HOURS):
                implied = balanced = 0.0
                for window in range(HOURS * record, HOURS * (record + 1)):
                    mfx, mfy, ps0, ps1, *_ = colres.it_window(date, window)
                    amount = convergence(mfx[::-1], mfy[::-1], reading) / run.area      # Pa per FLUX_SECONDS
                    amount *= 3600 / FLUX_SECONDS                                       # Pa per window
                    below = np.concatenate([np.zeros((1,) + amount.shape[1:]), np.cumsum(amount, axis=0)])
                    flux = below - b[:, None, None, None] * (ps1 - ps0)          # its surface value is the residual
                    p = column(ps0)
                    share = np.maximum(p - p[top], 0) / (p[-1] - p[top])       # of the hybrid layers' air, above
                    implied, balanced = implied + flux, balanced + flux - share * flux[-1]
                stored = np.moveaxis(d["cm"][record].astype(float), 1, 0) * C.GRAVITY / run.area
                for k in PIPELINE_INTERFACES:
                    for name, mask in classes.items():
                        sums.add((reading, k, name), implied[k][mask], stored[k][mask])
                        sums.add((reading, k, name, "balanced"), balanced[k][mask], stored[k][mask])
    report.line(f"pipeline: RMS(binary cm - cm from the raw fluxes) / RMS(cm), {date}, 3-hour sums, by interface; "
                "after | the same with the column balance")
    for reading in dumps:
        report.line(f"  binary built with {reading} faces, raw fluxes read the same way: " + ", ".join(classes))
        for k in PIPELINE_INTERFACES:
            row = [sums.misfit((reading, k, name)) for name in classes]
            after = [sums.misfit((reading, k, name, "balanced")) for name in classes]
            report.data[f"pipeline|{reading}|{k}"], report.data[f"balanced|{reading}|{k}"] = row, after
            report.line(f"    {(a[k] + b[k] * C.REFERENCE_PS_PA) / 100:6.1f} hPa  "
                        + " | ".join("  ".join(f"{x:.1e}" for x in values) for values in (row, after)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--run", nargs=1, required=True, metavar="LABEL=FILE")
    ap.add_argument("--dates", nargs="+", default=["20211201", "20211203", "20211205"])
    ap.add_argument("--cm", nargs="+", default=[], metavar="READING=FILE")
    args = ap.parse_args()
    run = next(iter(C.parse_runs(args.run).values()))
    report = C.Report()
    archive_tests(run, args.dates, report)
    if args.cm:
        pipeline_test(run, C.labelled(args.cm), report)
    report.save(args.out)


if __name__ == "__main__":
    main()
