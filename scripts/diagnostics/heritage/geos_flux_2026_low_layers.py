"""Lowest layers (default k70-72, 1-based, k=1 TOA) of a tracer: A vs B per output frame and region.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_low_layers.py runA.nc runB.nc [tracer=co2_natural] [labA labB]

Per frame, region (SH lat<-30, TR |lat|<=30, NH lat>30) and layer: |Lap|RMS A/B and rel (=|Lap|RMS/std).
Noise-vs-structure diagnostics for the difference D = B - A (no land mask in the raw GEOS-IT files):
  relD   = |Lap D|RMS / std(D): ~1.1 for cell-to-cell white noise, small for smooth structure
  corr(|D|, |dA|): dA = A(t) - A(0) in the same layer, the locally accumulated (mostly surface-flux)
                   signal; positive => the difference sits where the surface-flux signal is
  |Lap|RMS of A and B split at the median of |dA| (high- vs low-signal cells)
"""
import sys
import numpy as np
from netCDF4 import Dataset

fa, fb = sys.argv[1], sys.argv[2]
tr = sys.argv[3] if len(sys.argv) > 3 else "co2_natural"
labA, labB = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("A", "B")
LAYERS = [69, 70, 71]                     # 0-based = k70..72
REG = {"SH": lambda la: la < -30.0, "TR": lambda la: np.abs(la) <= 30.0, "NH": lambda la: la > 30.0}
a = Dataset(fa); b = Dataset(fb)
for d in (a, b):
    d.set_auto_mask(False)
lat = a["lats"][:]; nt = a[tr].shape[0]
t_h = np.arange(nt) * 3.0
inner = (slice(None), slice(1, -1), slice(1, -1))


def lap(f):            # f [p, j, i] -> 5-pt Laplacian on panel interior [p, j-2, i-2]
    return f[:, 1:-1, 1:-1] - 0.25 * (f[:, 1:-1, 2:] + f[:, 1:-1, :-2] + f[:, 2:, 1:-1] + f[:, :-2, 1:-1])


def lstat(f, msk):
    L = lap(f)[msk]; v = f[inner][msk]
    return np.sqrt(np.mean(L ** 2)), np.std(v)


print(f"A = {labA}: {fa}\nB = {labB}: {fb}\ntracer {tr}, layers k70-72 (1-based)\n")
print("per frame: |Lap|RMS A / B, B/A, rel A / rel B   (columns: k70 | k71 | k72)")
summary = {}
for rname, rf in REG.items():
    msk = rf(lat)[inner]
    print(f"region {rname}")
    for t in range(1, nt):
        line = f"  t={t_h[t]:4.0f} h"
        for k in LAYERS:
            A = a[tr][t, k].astype(np.float64); B = b[tr][t, k].astype(np.float64)
            la, sa = lstat(A, msk); lb, sb = lstat(B, msk)
            summary.setdefault((rname, k), []).append(lb / la)
            line += f" | {la:.3e}/{lb:.3e} {lb/la:5.3f} {la/sa:.3f}/{lb/sb:.3f}"
        print(line)
print("\nB/A of |Lap|RMS over frames 3..24 h: min / mean / max, and frames with B>A")
for (r, k), v in summary.items():
    v = np.array(v)
    print(f"  {r} k{k+1}: {v.min():.3f} / {v.mean():.3f} / {v.max():.3f}   B>A in {np.sum(v > 1)}/{len(v)} frames")

print("\nnoise vs structure of D = B - A (per region, k70-72), at 12 h and 24 h")
for t in (4, 8):
    for rname, rf in REG.items():
        msk = rf(lat)[inner]
        out = []
        for k in LAYERS:
            A = a[tr][t, k].astype(np.float64); B = b[tr][t, k].astype(np.float64)
            A0 = a[tr][0, k].astype(np.float64)
            D = B - A; dA = A - A0
            lD, sD = lstat(D, msk)
            c = np.corrcoef(np.abs(D[inner][msk]), np.abs(dA[inner][msk]))[0, 1]
            hi = np.abs(dA[inner]) >= np.median(np.abs(dA[inner][msk]))
            la_hi, _ = lstat(A, msk & hi); lb_hi, _ = lstat(B, msk & hi)
            la_lo, _ = lstat(A, msk & ~hi); lb_lo, _ = lstat(B, msk & ~hi)
            out.append(f"k{k+1}: relD {lD/sD:.2f} corr(|D|,|dA|) {c:+.2f} B/A hi-signal {lb_hi/la_hi:.3f} lo-signal {lb_lo/la_lo:.3f}")
        print(f"  t={t_h[t]:4.0f} h {rname}: " + " | ".join(out))
