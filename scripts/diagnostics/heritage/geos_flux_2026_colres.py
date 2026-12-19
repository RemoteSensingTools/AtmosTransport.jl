"""Shared helpers of the independent column-continuity checks of GEOS native
MFXC/MFYC (total air), 2026-12-19; see the developer note
docs/resources/developer_notes/GEOS_NATIVE_MASS_FLUX_CONVENTION_2026-12-19.md.

The seam conventions here are written independently of the repository code
(FV3 tile layout read from the GEOS-FP gridspec contacts). Arrays are numpy
[p, j, i] (file order Ydim, Xdim).

Environment (read-only data):
  GEOS_IT_ROOT     GEOS-IT C180 archive, YYYYMMDD/GEOSIT.YYYYMMDD.<collection>.C180.nc
  GEOS_FP_ROOT     GEOS-FP C720 archive, YYYYMMDD/GEOS.fp.asm.<collection>.<date>_HHMM.V01.nc4
  GEOS_FLUX_AREAS  directory holding areas_C180.bin and areas_C720.bin, written by
                   geos_flux_2026_dump_areas.jl
"""
import os
import re
import sys
import numpy as np
import netCDF4 as nc


def _env_dir(name):
    path = os.environ.get(name)
    if not path:
        sys.exit(f"set {name} (see the docstring of geos_flux_2026_colres.py)")
    return path


class _Root:
    """Directory named by an environment variable, read when first used."""
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return _env_dir(self.name)

    __format__ = lambda self, spec: format(str(self), spec)


IT = _Root("GEOS_IT_ROOT")
FP = _Root("GEOS_FP_ROOT")
AREAS = _Root("GEOS_FLUX_AREAS")
COEFFICIENTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "..", "..", "config", "geos_L72_coefficients.toml")

# E/N edge of panel p (0-based) -> (q, edge of q, reversed along edge)
# FV3 / GEOS gridspec contacts: [W, N, E, S] = P1:5 3 2 6 ... (verified below)
EN = {(0, 'E'): (1, 'W', False), (0, 'N'): (2, 'W', True),
      (1, 'E'): (3, 'S', True),  (1, 'N'): (2, 'S', False),
      (2, 'E'): (3, 'W', False), (2, 'N'): (4, 'W', True),
      (3, 'E'): (5, 'S', True),  (3, 'N'): (4, 'S', False),
      (4, 'E'): (5, 'W', False), (4, 'N'): (0, 'W', True),
      (5, 'E'): (1, 'S', True),  (5, 'N'): (0, 'S', False)}


def l72_coefficients():
    """Hybrid a [Pa] and b of the 73 L72 interfaces, top-down, from the repository's
    config/geos_L72_coefficients.toml (read with a regex: no TOML package needed)."""
    text = open(COEFFICIENTS).read()

    def grab(name):
        body = re.search(r"(?m)^\s*%s\s*=\s*\[(.*?)\]" % name, text, re.S).group(1)
        body = re.sub(r"#.*", "", body)
        return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", body)])
    return grab("a"), grab("b")


def areas(Nc):
    A = np.fromfile(f"{AREAS}/areas_C{Nc}.bin", dtype=np.float64).reshape(Nc, Nc)  # [j, i]
    return A


def edge_cells(e, Nc):
    """(j, i) index arrays of the edge row of a panel, along-edge s = 0..Nc-1."""
    s = np.arange(Nc)
    if e == 'E':
        return s, np.full(Nc, Nc - 1)
    if e == 'W':
        return s, np.zeros(Nc, int)
    if e == 'N':
        return np.full(Nc, Nc - 1), s
    return np.zeros(Nc, int), s


def ws_face(Fx, Fy, q, e, t):
    """West/south face flux of panel q's edge e at along-edge positions t."""
    j, i = edge_cells(e, Fx.shape[1])
    return Fx[q, t, 0] if e == 'W' else Fy[q, 0, t]


def check_lonlat(lons, lats):
    """Mean centre distance (in units of local dx) across each seam for offsets -1, 0, +1."""
    Nc = lons.shape[1]
    lo, la = np.deg2rad(lons), np.deg2rad(lats)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    res = {}
    for (p, e), (q, eq, rev) in EN.items():
        jp, ip = edge_cells(e, Nc)
        jq, iq = edge_cells(eq, Nc)
        s = np.arange(2, Nc - 2)
        dx = np.linalg.norm(xyz[p, jp[s], ip[s]] - xyz[p, jp[s - 1], ip[s - 1]], axis=-1).mean()
        out = []
        for off in (-1, 0, 1):
            t = (Nc - 1 - s if rev else s) + off
            d = np.linalg.norm(xyz[p, jp[s], ip[s]] - xyz[q, jq[t], iq[t]], axis=-1).mean()
            out.append(d / dx)
        res[(p, e)] = out
    return res


def divergence(Fx, Fy, edge_override=None, sign=1.0, off=0, flip_rev=False):
    """Outflow divergence E - W + N - S of column fluxes stored on W/S faces."""
    P, Nc, _ = Fx.shape
    east = np.empty_like(Fx)
    north = np.empty_like(Fy)
    east[:, :, :-1] = Fx[:, :, 1:]
    north[:, :-1, :] = Fy[:, 1:, :]
    s = np.arange(Nc)
    for (p, e), (q, eq, rev) in EN.items():
        r = rev ^ flip_rev
        t = np.clip((Nc - 1 - s if r else s) + off, 0, Nc - 1)
        v = sign * ws_face(Fx, Fy, q, eq, t)
        if e == 'E':
            east[p, :, Nc - 1] = v
        else:
            north[p, Nc - 1, :] = v
    return east - Fx + north - Fy


def block(x, b):
    P, Nc, _ = x.shape
    n = Nc // b
    return x[:, :n * b, :n * b].reshape(P, n, b, n, b).sum(axis=(2, 4))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ---------------------------------------------------------------- readers
def it_window(date, w, levsel=None):
    d = f"{IT}/{date}"
    a1 = nc.Dataset(f"{d}/GEOSIT.{date}.CTM_A1.C180.nc")
    i1 = nc.Dataset(f"{d}/GEOSIT.{date}.CTM_I1.C180.nc")
    a1.set_auto_mask(False); i1.set_auto_mask(False)
    mfx = a1['MFXC'][w].astype(np.float64)  # [lev, p, j, i]
    mfy = a1['MFYC'][w].astype(np.float64)
    ps0 = i1['PS'][w].astype(np.float64) * 100.0
    if w + 1 < 24:
        ps1 = i1['PS'][w + 1].astype(np.float64) * 100.0
    else:
        nd = next_date(date)
        i1n = nc.Dataset(f"{IT}/{nd}/GEOSIT.{nd}.CTM_I1.C180.nc"); i1n.set_auto_mask(False)
        ps1 = i1n['PS'][0].astype(np.float64) * 100.0
    return mfx, mfy, ps0, ps1, a1, i1


def next_date(date):
    import datetime as dt
    d = dt.datetime.strptime(date, "%Y%m%d") + dt.timedelta(days=1)
    return d.strftime("%Y%m%d")


def fp_colflux(date, w):
    """Column-summed MFXC/MFYC of tavg window w (HH30, covering HH..HH+1)."""
    f = f"{FP}/{date}/GEOS.fp.asm.tavg_1hr_ctm_c0720_v72.{date}_{w:02d}30.V01.nc4"
    d = nc.Dataset(f); d.set_auto_mask(False)
    Fx = np.zeros((6, 720, 720)); Fy = np.zeros((6, 720, 720))
    for k in range(72):
        Fx += d['MFXC'][0, k].astype(np.float64)
        Fy += d['MFYC'][0, k].astype(np.float64)
    return Fx, Fy


def fp_ps(date, h):
    if h == 24:
        date, h = next_date(date), 0
    f = f"{FP}/{date}/GEOS.fp.asm.inst_1hr_ctm_c0720_v72.{date}_{h:02d}00.V01.nc4"
    d = nc.Dataset(f); d.set_auto_mask(False)
    return d['PS'][0].astype(np.float64)
