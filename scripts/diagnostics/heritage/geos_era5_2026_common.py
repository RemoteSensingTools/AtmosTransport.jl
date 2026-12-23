"""Shared helpers of the GEOS-IT / ERA5 / MERRA-2 comparison on C180, 1-5 December 2021
(developer note GEOS_IT_ERA5_MERRA2_COMPARISON_2026-12-23.md).

Contents: snapshot reader, cube geometry and cross-panel neighbours, grid-scale roughness,
aggregation of one column layering onto another, conservative binning in dry pressure,
weighted statistics, and the text/JSON report writer.

Fields are (layer, panel, j, i) with layer 0 at the top of the atmosphere. Layer numbers in
the note and in the printed tables are 1-based (k1 = top layer).
"""
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

import geos_flux_2026_colres as colres

GRAVITY = 9.80665              # m s-2; turns dry air mass per area into dry pressure
NC = 180                       # cells per panel edge
REFERENCE_PS_PA = 1.0e5        # surface pressure at which L72 layers are labelled
STRATOSPHERE_BOTTOM_HPA = 80.0
UTLS_BOTTOM_HPA = 300.0
CORNER_MERGE_RADIUS = 1.0e-5   # radians; coincident panel corners (cell size is about 9e-3)
LOCAL_WINDOW = 15              # cells; side of the moving window of the local roughness

# Common dry-pressure layer edges [hPa] and latitude bins of the zonal-mean sections
SECTION_EDGES_HPA = np.array(
    [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 85, 100, 125, 150, 175, 200, 250, 300, 350,
     400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 875, 900, 925, 950, 975, 1000, 1025,
     1100], float)
SECTION_LAT_EDGES = np.arange(-90.0, 90.5, 2.0)
COVERAGE_MIN = 0.1             # smallest share of a (layer, bin) above ground that is used
# latitude range [deg] and dry-pressure range [hPa] of the box means
BOXES = {"30-70N 925-1100 hPa": ((30, 70), (925, 1100)), "30-70N 700-925 hPa": ((30, 70), (700, 925)),
         "30-70N 300-700 hPa": ((30, 70), (300, 700)), "30-70N 500-700 hPa": ((30, 70), (500, 700)),
         "30-70N 300-500 hPa": ((30, 70), (300, 500)), "20S-20N 500-1100 hPa": ((-20, 20), (500, 1100)),
         "20S-20N 100-500 hPa": ((-20, 20), (100, 500)), "10S-10N 10-30 hPa": ((-10, 10), (10, 30)),
         "10S-10N 3-7 hPa": ((-10, 10), (3, 7))}

# tracer -> (factor from mol/mol, unit, long name)
UNITS = {"co2_natural": (1e6, "ppm", "natural CO2"), "co2_fossil": (1e6, "ppm", "fossil CO2"),
         "co2_total": (1e6, "ppm", "total CO2"), "sf6": (1e12, "ppt", "SF6"),
         "rn222": (1e21, "1e-21 mol/mol", "Rn-222")}
COMPOSITE = {"co2_total": ("co2_natural", "co2_fossil")}

_a, _b = colres.l72_coefficients()
L72_MID_HPA = 0.5 * (_a[:-1] + _a[1:] + (_b[:-1] + _b[1:]) * REFERENCE_PS_PA) / 100
BANDS = {"stratosphere k1-36": np.where(L72_MID_HPA < STRATOSPHERE_BOTTOM_HPA)[0],
         "UTLS k37-44": np.where((L72_MID_HPA >= STRATOSPHERE_BOTTOM_HPA)
                                 & (L72_MID_HPA <= UTLS_BOTTOM_HPA))[0],
         "troposphere k45-72": np.where(L72_MID_HPA > UTLS_BOTTOM_HPA)[0]}
REGIONS = {"80-30S": (-80, -30), "30S-30N": (-30, 30), "30-80N": (30, 80)}      # degrees north
MAIN_REGION = "80-30S"
STEADY_LAG_HOURS = 48.0        # times this far apart share no weather in `steady_share`
GRID_TOLERANCE = 1.0e-5        # largest difference of a unit-vector component of the same cell centre


# ---------------------------------------------------------------- reading
def labelled(items):
    """["G=a.nc", "M=b.nc"] -> {"G": "a.nc", "M": "b.nc"}; a label may be used once only."""
    pairs = {}
    for item in items:
        label, _, value = item.partition("=")
        if not label or not value or label in pairs:
            sys.exit(f"{item!r}: expected LABEL=FILE with a label that is used once")
        pairs[label] = value
    return pairs


def parse_runs(items):
    """["G=run.nc", "E=dir/run_*.nc"] -> {"G": Run, "E": Run} on one grid; quote patterns in the shell."""
    runs = {}
    for label, pattern in labelled(items).items():
        paths = sorted(glob.glob(os.path.expanduser(pattern)))
        if not paths:
            sys.exit(f"no file matches {pattern!r} (run {label!r})")
        runs[label] = Run(paths)
    first = next(iter(runs.values()), None)
    for label, run in runs.items():
        centre, other = (unit_vectors(x.lon, x.lat) for x in (first, run))
        if centre.shape != other.shape or np.abs(centre - other).max() > GRID_TOLERANCE:
            sys.exit(f"run {label!r} is not on the grid of the first run")
    return runs


class Run:
    """Snapshots of one transport run: one NetCDF file or consecutive daily files. Hours count
    from the first snapshot, 2021-12-01 00 UTC in all runs of the note (the time units of run J
    name another origin)."""

    def __init__(self, paths):
        self.files = [Dataset(p) for p in paths]
        self.names = [os.path.basename(p) for p in paths]
        for d in self.files:
            d.set_auto_mask(False)
        v = self.files[0].variables
        self.lat, self.lon, self.area = (np.asarray(v[n][:], float) for n in ("lats", "lons", "cell_area"))
        self.corner_lat, self.corner_lon = (np.asarray(v[n][:], float) for n in ("corner_lats", "corner_lons"))
        self.tracers = [n for n, x in v.items() if x.dimensions == ("time", "lev", "nf", "Ydim", "Xdim")
                        and not n.startswith("air_mass")]
        self.frames = []
        for i, d in enumerate(self.files):
            assert d["time"].units == self.files[0]["time"].units and d["time"].units.startswith("hours since")
            self.frames += [(float(t), i, j) for j, t in enumerate(d["time"][:])]
        self.frames.sort()
        self.frames = [(t - self.frames[0][0], i, j) for t, i, j in self.frames]
        self.hours = np.array([f[0] for f in self.frames])
        assert len(np.unique(self.hours)) == len(self.hours), "duplicate snapshot times"
        column = v["air_mass_per_area"][0, :, 0, NC // 2, NC // 2]
        self.top_first = column[0] < column[-1]
        self.nlev = len(column)

    def frame(self, hour):
        """Index of the snapshot at `hour`, None when the run does not reach it."""
        hit = np.where(np.isclose(self.hours, hour))[0]
        return int(hit[0]) if len(hit) else None

    def at(self, hour):
        """Index of the snapshot at `hour`; stops when the run does not have it."""
        t = self.frame(hour)
        if t is None:
            sys.exit(f"{self.names[0]}: no snapshot at {hour:g} h")
        return t

    def _read(self, name, t):
        _, i, j = self.frames[t]
        return np.asarray(self.files[i][name][j], np.float64)

    def field(self, name, t):
        if name in COMPOSITE:
            return sum(self.field(part, t) for part in COMPOSITE[name])
        x = self._read(name, t)
        return x if self.top_first else x[::-1]

    def air(self, t):
        """Dry air mass per area of every layer [kg m-2]."""
        return self.field("air_mass_per_area", t)

    def column_mean(self, name, t):
        """Dry-air-mass-weighted column mean mole fraction [mol/mol], as written by the model."""
        if name in COMPOSITE:
            return sum(self.column_mean(part, t) for part in COMPOSITE[name])
        return self._read(f"{name}_column_mean", t)


class Report:
    """Collects printed lines and a JSON tree; `save` writes <prefix>.txt and <prefix>.json."""

    def __init__(self):
        self.lines, self.data = [], {}

    def line(self, text=""):
        print(text, flush=True)
        self.lines.append(text)

    def save(self, prefix):
        os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
        with open(f"{prefix}.txt", "w") as f:
            f.write("\n".join(self.lines) + "\n")
        with open(f"{prefix}.json", "w") as f:
            json.dump(self.data, f, indent=1)


# ---------------------------------------------------------------- cube geometry
def lat_band(lat, low, high):
    return (lat > low) & (lat < high)


def edge_distance():
    """Cells between a cell and the nearest edge of its panel (0 = edge row)."""
    j, i = np.meshgrid(np.arange(NC), np.arange(NC), indexing="ij")
    return np.broadcast_to(np.minimum(np.minimum(i, j), np.minimum(NC - 1 - i, NC - 1 - j)), (6, NC, NC))


def neighbours(run):
    """(6 NC NC, 4) flat indices of the edge neighbours of every cell, across panels too,
    found from shared cell corners (independent of the model's connectivity tables)."""
    points = unit_vectors(run.corner_lon, run.corner_lat).reshape(-1, 3)
    tree = cKDTree(points)
    # every corner is named by the smallest index among the corners at the same place
    name = np.array([min(hit) for hit in tree.query_ball_point(points, CORNER_MERGE_RADIUS)])
    name = name.reshape(6, NC + 1, NC + 1)
    sw, se, nw, ne = name[:, :-1, :-1], name[:, :-1, 1:], name[:, 1:, :-1], name[:, 1:, 1:]
    ends = np.stack([np.stack([sw, nw], -1), np.stack([se, ne], -1),
                     np.stack([sw, se], -1), np.stack([nw, ne], -1)], 3).reshape(-1, 2)
    key = ends.min(1) * len(points) + ends.max(1)
    order = np.argsort(key, kind="stable")
    first, second = order[0::2], order[1::2]
    assert np.array_equal(key[first], key[second]), "a cell edge without exactly one partner"
    partner = np.empty(len(key), int)
    partner[first], partner[second] = second // 4, first // 4
    return partner.reshape(-1, 4)


def unit_vectors(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def block_mean(x, weight, size):
    """Weighted mean over size x size cells of each panel; returns (mean, summed weight)."""
    n = NC // size
    fold = lambda y: y.reshape(*y.shape[:-2], n, size, n, size).sum((-3, -1))
    total = fold(weight)
    return fold(x * weight) / total, total


# ---------------------------------------------------------------- grid-scale roughness
def interior(mask):
    """The cells off the panel edge rows, where `laplacian` is defined."""
    return mask[..., 1:-1, 1:-1]


def region_mask(lat, name):
    """Cells of one of REGIONS off the panel edge rows."""
    return interior(lat_band(lat, *REGIONS[name]))


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def laplacian(f):
    """f minus the mean of its four neighbours, for the cells off the panel edge rows."""
    return f[..., 1:-1, 1:-1] - 0.25 * (f[..., 1:-1, 2:] + f[..., 1:-1, :-2]
                                        + f[..., 2:, 1:-1] + f[..., :-2, 1:-1])


def sphere_laplacian(f, table):
    """Same quantity for every cell, with the neighbours of `neighbours`."""
    flat = f.reshape(f.shape[0], -1)
    return (flat - 0.25 * flat[:, table].sum(-1)).reshape(f.shape)


def layer_rms(x, mask):
    """RMS over the masked cells, one value per layer."""
    return rms(x[:, mask], axis=1)


def pooled(profile, layers):
    """RMS over the cells of several layers together (every layer has the same cells)."""
    return float(rms(profile[layers]))


def steady_share(series, hours):
    """Share of the variance of (time, cell) values that stays in place: mean covariance between
    times at least STEADY_LAG_HOURS apart over the mean variance. Unlike the variance of the time
    mean it has no bias from the finite number of times."""
    covariance = series @ series.T / series.shape[1]
    apart = np.abs(hours[:, None] - hours[None]) >= STEADY_LAG_HOURS
    return float(covariance[apart].mean() / np.diag(covariance).mean())


def local_mean_square(f):
    """Mean squared Laplacian in a moving LOCAL_WINDOW x LOCAL_WINDOW window of a (6, j, i) field."""
    return uniform_filter(laplacian(f) ** 2, size=(1, LOCAL_WINDOW, LOCAL_WINDOW), mode="nearest")


# ---------------------------------------------------------------- vertical remapping
def _edges(m):
    """Cumulative sum from the top with a leading zero: interface values from layer values."""
    return np.concatenate([np.zeros((1,) + m.shape[1:]), np.cumsum(m, axis=0)])


class ColumnCut:
    """Cuts source columns at given interfaces. The tracer is constant and the air mass is
    uniform within each source layer, so tracer content and air mass are conserved."""

    def __init__(self, m, targets):
        """m (layer, column): dry air mass per area; targets (interface, column): the same
        quantity accumulated from the model top, increasing."""
        source = _edges(m)
        n = m.shape[0]
        self.m, self.above, self.part = m, [], []
        for target in targets:
            layer = (source[1:] <= target[None]).sum(0)      # source layers fully above
            inside = np.minimum(layer, n - 1)[None]
            top = np.take_along_axis(source, inside, 0)[0]
            depth = np.take_along_axis(source, inside + 1, 0)[0] - top
            part = np.clip((target - top) / np.where(depth > 0, depth, 1.0), 0.0, 1.0)
            self.above.append(layer)
            self.part.append(np.where(layer >= n, 0.0, part))
        self.above, self.part = np.array(self.above), np.array(self.part)

    def content(self, chi):
        """chi (layer, column) -> tracer content [mol/mol kg m-2] between successive interfaces."""
        inside = np.minimum(self.above, len(chi) - 1)
        cut = np.take_along_axis(chi * self.m, inside, 0) * self.part
        return np.diff(np.take_along_axis(_edges(chi * self.m), self.above, 0) + cut, axis=0)


def aggregate_layers(chi_list, m, m_reference):
    """Conservative aggregation of columns onto another layering. The reference interfaces are
    placed at the same fractions of the column's dry air mass. Returns the aggregated mole
    fractions and dry air mass per area, both on the reference layers."""
    shape = m_reference.shape
    m = m.reshape(len(m), -1)
    reference = _edges(m_reference.reshape(shape[0], -1))
    total = _edges(m)[-1]
    targets = reference / reference[-1] * total
    targets[-1] = total
    cut = ColumnCut(m, targets)
    m_new = np.diff(targets, axis=0)
    chi_new = [(cut.content(chi.reshape(len(chi), -1)) / m_new).reshape(shape) for chi in chi_list]
    return chi_new, m_new.reshape(shape)


class PressureBinner:
    """Zonal means on the common dry-pressure layers and latitude bins. Dry pressure is
    GRAVITY times the dry air mass accumulated from the model top (zero there)."""

    def __init__(self, m, lat, area):
        m = m.reshape(len(m), -1)
        edges = SECTION_EDGES_HPA[:, None] * 100 / GRAVITY
        surface = _edges(m)[-1]
        self.cut = ColumnCut(m, np.broadcast_to(edges, (len(edges), m.shape[1])))
        self.m = np.diff(np.minimum(edges, surface[None]), axis=0)
        self.area = area.ravel()
        self.nbin = len(SECTION_LAT_EDGES) - 1
        self.bin = np.clip(np.digitize(lat.ravel(), SECTION_LAT_EDGES) - 1, 0, self.nbin - 1)

    def _zonal(self, x):
        return np.stack([np.bincount(self.bin, row * self.area, minlength=self.nbin) for row in x])

    def section(self, chi):
        """chi (layer, ...) -> mole fraction and air mass [kg], both (pressure layer, bin)."""
        mass = self._zonal(self.m)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._zonal(self.cut.content(chi.reshape(len(chi), -1))) / mass, mass


def box_means(chi_list, m, lat, area):
    """Mean mole fraction of every tracer in every one of BOXES, (tracer, box). A layer that is
    cut by a box edge contributes the part of its air mass inside, on the column's own layers."""
    m = m.reshape(len(m), -1)
    out = np.empty((len(chi_list), len(BOXES)))
    for n, ((south, north), (top, bottom)) in enumerate(BOXES.values()):
        cells = lat_band(lat, south, north).ravel()
        column = m[:, cells]
        edges = np.repeat(np.array([[top], [bottom]]) * 100 / GRAVITY, column.shape[1], axis=1)
        cut, weight = ColumnCut(column, edges), area.ravel()[cells]
        mass = (np.diff(np.minimum(edges, column.sum(0)), axis=0)[0] * weight).sum()
        for t, chi in enumerate(chi_list):
            out[t, n] = (cut.content(chi.reshape(len(chi), -1)[:, cells])[0] * weight).sum() / mass
    return out


# ---------------------------------------------------------------- statistics
def coverage(mass, lat, area):
    """Air mass of each (layer, bin) over the mass it would hold entirely above ground."""
    nbin = len(SECTION_LAT_EDGES) - 1
    where = np.clip(np.digitize(lat.ravel(), SECTION_LAT_EDGES) - 1, 0, nbin - 1)
    bin_area = np.bincount(where, area.ravel(), minlength=nbin)
    return mass / (np.diff(SECTION_EDGES_HPA)[:, None] * 100 / GRAVITY * bin_area)


def weighted_rms(x, w):
    ok = np.isfinite(x) & (w > 0)
    return float(np.sqrt((w[ok] * x[ok] ** 2).sum() / w[ok].sum())) if ok.any() else float("nan")


def weighted_mean(x, w):
    ok = np.isfinite(x) & (w > 0)
    return float((w[ok] * x[ok]).sum() / w[ok].sum())


def weighted_correlation(x, y, w):
    x, y = x - weighted_mean(x, w), y - weighted_mean(y, w)
    scale = np.sqrt((w * x ** 2).sum() * (w * y ** 2).sum())
    return float((w * x * y).sum() / scale) if scale > 0 else float("nan")
