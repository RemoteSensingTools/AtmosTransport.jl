"""Where does the gap between the raw-flux OMEGA check (corr 0.99, geos_flux_2026_strat_test.py)
and the binary cm OMEGA check by interface averaging (corr 0.955) open?  2021-12-01,
windows 1-3 vs A3dyn record 1.

  GEOS_IT_ROOT=<GEOS-IT C180 archive> GEOS_FLUX_AREAS=<dir of areas_C180.bin> \
  python3 -I scripts/diagnostics/heritage/geos_flux_2026_omega_method_check.py cm_fix_w1-3.nc cm_base_w1-3.nc

The two inputs are written by geos_flux_2026_dump_cm.jl (windows 1 to 3) from the
fix and the base binary.

Fields, all top-down, Pa/h (downward mass flux per area, = omega-like):
  raw_ws / raw_en : implied cm from raw MFXC/MFYC (total air), W/S or E/N faces, built with
                    geos_flux_2026_colres.py (no bytecode written)
  bin_fix/bin_base: binary cm summed over windows 1-3, * g / A / 3 h (dry air)
Methods (B=0 levels only):
  R   layer mid: cm averaged to layer mid vs OMEGA at layer mid; 3-cell panel margin; Pa/h
  M   interface: OMEGA averaged to interfaces * (1-q) vs cm at interfaces; all cells; kg (x A)
  M1  = M in Pa/h (no area weighting)
  M2  = M1 on the 3-cell-margin interior
  M3  = M2 without (1-q)
  R and M3 differ only in which quantity is averaged between interface and layer mid.
Reported per field and method, mean over B=0 levels: corr, RMS ratio X/OMEGA, grid-scale
ratio (RMS minus 3x3 mean, panel interior) X/OMEGA; and direct binary vs raw_ws agreement.
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import netCDF4 as nc
import geos_flux_2026_colres as C

G = 9.80665
date = "20211201"; Nc = 180; N = 8.0
fix_nc, base_nc = sys.argv[1], sys.argv[2]


def load_bin(path):
    d = nc.Dataset(path); d.set_auto_mask(False)
    cm = d["cm_sum_kg"][:].astype(np.float64)          # [p, ifc, j, i]
    A = d["area"][:].astype(np.float64)                 # [j, i]
    q = d["qv_sum"][:].astype(np.float64) / 3.0         # [p, lev, j, i]
    return (np.transpose(cm, (1, 0, 2, 3)) * G / A / 3.0, A, np.transpose(q, (1, 0, 2, 3)),
            d["A_ifc"][:].astype(np.float64), d["B_ifc"][:].astype(np.float64))


bin_fix, A_bin, q, ak, bk = load_bin(fix_nc)
bin_base = load_bin(base_nc)[0]
A = C.areas(Nc)
print(f"area check: max |A_bin/A_colres - 1| = {np.max(np.abs(A_bin / A - 1)):.2e}")
dA = np.diff(ak); dB = np.diff(bk)
pure = np.where(dB == 0)[0]                 # layers 0..39
ifc_b0 = np.arange(1, pure.max() + 2)       # interior interfaces with B=0: 1..40
print(f"pure layers 0..{pure.max()}, B=0 interior interfaces {ifc_b0[0]}..{ifc_b0[-1]} "
      f"(p = {ak[ifc_b0[0]]/100:.3f}..{ak[ifc_b0[-1]]/100:.1f} hPa)")

# ---- implied cm from raw fluxes (same algebra as geos_flux_2026_strat_test.py) -----------
def per_level_div_en(Fx, Fy):
    D = np.full(Fx.shape, np.nan)
    D[:, :, 1:, 1:] = (Fx[:, :, 1:, 1:] - Fx[:, :, 1:, :-1]) + (Fy[:, :, 1:, 1:] - Fy[:, :, :-1, 1:])
    return D

raw_ws = 0; raw_en = 0
for w in (0, 1, 2):
    mfx, mfy, ps0, ps1, a1, i1 = C.it_window(date, w)
    Fx = mfx[::-1]; Fy = mfy[::-1]
    dd = (dA[:, None, None, None] + dB[:, None, None, None] * ps1[None]) - \
         (dA[:, None, None, None] + dB[:, None, None, None] * ps0[None])
    Dws = np.stack([C.divergence(Fx[k], Fy[k]) for k in range(Fx.shape[0])])
    Den = np.nan_to_num(per_level_div_en(Fx, Fy))
    raw_ws = raw_ws + np.cumsum(-dd - N * Dws / A, axis=0) / 3
    raw_en = raw_en + np.cumsum(-dd - N * Den / A, axis=0) / 3
z = np.zeros((1,) + raw_ws.shape[1:])
raw_ws = np.concatenate([z, raw_ws]); raw_en = np.concatenate([z, raw_en])   # interfaces 0..72

d3 = nc.Dataset(f"{C.IT}/{date}/GEOSIT.{date}.A3dyn.C180.nc"); d3.set_auto_mask(False)
om = d3["OMEGA"][0].astype(np.float64)[::-1] * 3600.0   # Pa/h, layer mid, top-down

INT = (slice(None), slice(3, -3), slice(3, -3))          # [p, j, i] interior with 3-cell margin
ALL = (slice(None), slice(None), slice(None))


def rough(f):          # f [p, j, i]: RMS of f minus 3x3 mean over panel interior
    c = f[:, 1:-1, 1:-1]
    m = sum(f[:, 1 + dj:Nc - 1 + dj, 1 + di:Nc - 1 + di] for dj in (-1, 0, 1) for di in (-1, 0, 1)) / 9
    return np.sqrt(np.mean((c - m) ** 2))


def stats(x, o, sl, w=None):
    xs = x[sl]; os_ = o[sl]
    if w is not None:
        xs = xs * w[sl[1:]]; os_ = os_ * w[sl[1:]]
    xs = xs.ravel(); os_ = os_.ravel()
    return np.corrcoef(xs, os_)[0, 1], np.sqrt(np.mean(xs ** 2)) / np.sqrt(np.mean(os_ ** 2))


def method(name, X):
    """per-level corr, rms ratio, rough ratio for one field X (interfaces 0..72)."""
    rows = []
    if name == "R":
        for k in pure:
            xm = 0.5 * (X[k] + X[k + 1]); o = om[k]
            c, r = stats(xm, o, INT); rows.append((c, r, rough(xm) / rough(o)))
        return np.array(rows)
    for k in ifc_b0:
        oi = 0.5 * (om[k - 1] + om[k])
        qi = 0.5 * (q[k - 1] + q[k])
        o = oi * (1 - qi) if name in ("M", "M1", "M2") else oi
        x = X[k]
        if name == "M":
            c, r = stats(x, o, ALL, A); rg = rough(x * A) / rough(o * A)
        elif name == "M1":
            c, r = stats(x, o, ALL); rg = rough(x) / rough(o)
        else:
            c, r = stats(x, o, INT); rg = rough(x) / rough(o)
        rows.append((c, r, rg))
    return np.array(rows)


fields = [("raw_ws", raw_ws), ("raw_en", raw_en), ("bin_fix", bin_fix), ("bin_base", bin_base)]
print("\nmean over B=0 levels: corr / RMS ratio X:OMEGA / grid-scale ratio X:OMEGA   [min-max corr]")
res = {}
for mname in ("M", "M1", "M2", "M3", "R"):
    line = f"{mname:3s}"
    for fname, X in fields:
        t = method(mname, X); res[(mname, fname)] = t
        line += f" | {fname} {t[:,0].mean():.3f}/{t[:,1].mean():.2f}/{t[:,2].mean():.2f} [{t[:,0].min():.3f}-{t[:,0].max():.3f}]"
    print(line)

print("\ndirect binary vs raw_ws at B=0 interfaces (Pa/h, interior margin 3 / all cells): corr, RMS(bin)/RMS(raw), RMS(bin-raw)/RMS(raw)")
for fname, X in (("bin_fix", bin_fix), ("bin_base", bin_base)):
    for lab, sl in (("interior", INT), ("all", ALL)):
        cs = []; rr = []; dr = []
        for k in ifc_b0:
            a = X[k][sl].ravel(); b = raw_ws[k][sl].ravel()
            cs.append(np.corrcoef(a, b)[0, 1]); rr.append(np.sqrt(np.mean(a**2) / np.mean(b**2)))
            dr.append(np.sqrt(np.mean((a - b)**2) / np.mean(b**2)))
        print(f"  {fname:8s} {lab:8s} corr {np.mean(cs):.4f} [{min(cs):.4f}-{max(cs):.4f}]  rms ratio {np.mean(rr):.3f}  rel diff {np.mean(dr):.2e} [{min(dr):.2e}-{max(dr):.2e}]")

# where are the binary-vs-raw differences: panel-edge rows vs interior
print("\nbin_fix - raw_ws, RMS by distance from panel edge (Pa/h), B=0 interfaces, normalized by RMS(raw_ws) of the interior")
e1 = np.minimum(np.arange(Nc), Nc - 1 - np.arange(Nc))
dist = np.minimum(e1[:, None], e1[None, :])           # [j, i] cells from the nearest panel edge
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 5), (6, 89)):
    msk = (dist >= lo) & (dist <= hi)
    d = np.concatenate([(bin_fix[k] - raw_ws[k])[:, msk].ravel() for k in ifc_b0])
    rref = np.sqrt(np.mean(np.concatenate([raw_ws[k][INT].ravel() for k in ifc_b0]) ** 2))
    o = np.concatenate([(0.5 * (om[k-1] + om[k]) - raw_ws[k])[:, msk].ravel() for k in ifc_b0])
    print(f"  edge distance {lo}-{hi}: RMS(bin_fix-raw_ws)/ref {np.sqrt(np.mean(d**2))/rref:.3f}   RMS(OMEGA_ifc-raw_ws)/ref {np.sqrt(np.mean(o**2))/rref:.3f}")

print("\nper level (B=0), method M2 and R, for raw_ws and bin_fix: corr / rms ratio / rough ratio")
for n, k in enumerate(ifc_b0):
    if n % 4 and k != ifc_b0[-1]:
        continue
    a = res[("M2", "raw_ws")][n]; b = res[("M2", "bin_fix")][n]
    c = res[("R", "raw_ws")][n]; e = res[("R", "bin_fix")][n]
    print(f"  ifc {k:2d} {ak[k]/100:8.3f} hPa  M2 raw {a[0]:.3f}/{a[1]:.2f}/{a[2]:.2f}  bin {b[0]:.3f}/{b[1]:.2f}/{b[2]:.2f}"
          f"   | layer {k-1:2d} R raw {c[0]:.3f}/{c[1]:.2f}/{c[2]:.2f}  bin {e[0]:.3f}/{e[1]:.2f}/{e[2]:.2f}")

# hypothesis: OMEGA_k = (cm_k + cm_k+1)/2 (layer mean of interface flux). Then M compares cm_k with a
# 1-2-1 vertically filtered cm; check that filter alone reproduces M's numbers, with no OMEGA involved.
print("\nvertical-filter test on bin_fix alone (interior, Pa/h): x = cm_k, y = (cm_k-1 + 2 cm_k + cm_k+1)/4")
cs = []; rr = []; rg = []
for k in ifc_b0:
    x = bin_fix[k]; y = 0.25 * (bin_fix[k-1] + 2 * bin_fix[k] + bin_fix[k+1])
    c, r = stats(x, y, INT); cs.append(c); rr.append(r); rg.append(rough(x) / rough(y))
print(f"  corr {np.mean(cs):.3f} [{min(cs):.3f}-{max(cs):.3f}]  RMS ratio {np.mean(rr):.2f}  grid-scale ratio {np.mean(rg):.2f}")
cs = []; rr = []
for k in pure:
    y = 0.5 * (bin_fix[k] + bin_fix[k+1]); c, r = stats(y, om[k], INT); cs.append(c); rr.append(r)
print(f"  for reference, layer-mean cm vs OMEGA (method R): corr {np.mean(cs):.3f}, RMS ratio {np.mean(rr):.2f}")
