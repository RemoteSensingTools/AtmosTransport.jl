"""Seam mapping of GEOS native MFXC/MFYC (west/south faces, total air): column
residual per seam for the FV3 mapping and for a one-cell along-edge offset, a
flipped seam sign and a flipped reversal; then the residual over blocks of b x b
cells with the steps per hour fitted from the pressure tendency (N_ols, N_rev).
GEOS-IT C180 or GEOS-FP C720, 2021-12-01.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_seam_test.py it|fp <window>

Needs GEOS_IT_ROOT or GEOS_FP_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py).
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *
import numpy as np

src = sys.argv[1]; date = "20211201"; w = int(sys.argv[2])
if src == "it":
    Nc = 180
    mfx, mfy, ps0, ps1, a1, i1 = it_window(date, w)
    Fx, Fy = mfx.sum(0), mfy.sum(0)
    lons, lats = a1['lons'][:], a1['lats'][:]
else:
    Nc = 720
    Fx, Fy = fp_colflux(date, w)
    ps0, ps1 = fp_ps(date, w), fp_ps(date, w + 1)
    d = nc.Dataset(f"{FP}/{date}/GEOS.fp.asm.inst_1hr_ctm_c0720_v72.{date}_0000.V01.nc4")
    lons, lats = d['lons'][:], d['lats'][:]
A = areas(Nc)
N = 3600.0 / 450.0

print(f"== {src} C{Nc} window {w}")
ll = check_lonlat(np.asarray(lons), np.asarray(lats))
print("centre distance across seam / dx for along-edge offset -1, 0, +1 (should be ~1 at 0):")
for k, v in ll.items():
    print(f"   P{k[0]+1}{k[1]}->P{EN[k][0]+1}{EN[k][1]} rev={EN[k][2]}:  " + "  ".join(f"{x:.3f}" for x in v))

dps = ps1 - ps0
def resid(D):
    return dps + N * D / A  # Pa/h

def report(name, **kw):
    R = resid(divergence(Fx, Fy, **kw))
    interior = rms(R[:, 2:-2, 2:-2])
    s = slice(1, Nc - 1)
    rows = []
    for (p, e), (q, eq, rev) in EN.items():
        if e == 'E':
            pr = R[p, s, Nc - 1]
        else:
            pr = R[p, Nc - 1, s]
        jq, iq = edge_cells(eq, Nc)
        qr = R[q, jq[s], iq[s]]
        rows.append((p, e, q, eq, rms(pr), rms(qr)))
    print(f"{name}: interior RMS {interior:.1f} Pa/h; E/N-side edge row RMS, W/S-side edge row RMS per seam:")
    print("   " + " | ".join(f"P{p+1}{e}/P{q+1}{eq} {a:.0f}/{b:.0f}" for p, e, q, eq, a, b in rows))
    return R

R0 = report("correct (off 0)")
report("along-edge offset -1", off=-1)
report("along-edge offset +1", off=+1)
report("edge sign flipped", sign=-1.0)
report("edge reversal flipped", flip_rev=True)
print(f"rms dPS {rms(dps):.1f} Pa/h")
# block sums
for b in ((1, 2, 3, 4, 6, 12, 30) if Nc == 180 else (1, 2, 4, 8, 16, 24, 48, 120)):
    Db = block(divergence(Fx, Fy), b); Ab = block(np.broadcast_to(A, Fx.shape).copy(), b)
    dpb = block(dps * A, b) / Ab
    Rb = dpb + N * Db / Ab
    # slope via OLS of -dps on D/A and reverse regression; N_tls from ratio of rms on large blocks
    x = (Db / Ab).ravel(); y = -dpb.ravel()
    ols = np.dot(x, y) / np.dot(x, x)
    rev = np.dot(y, y) / np.dot(x, y)
    print(f"block {b:4d} ({b*100*180//Nc/100:.2f} C180 cells): resid RMS {rms(Rb):8.2f} Pa/h  rms dPS {rms(dpb):7.2f}"
          f"  corr {np.corrcoef(x, y)[0,1]:.3f}  N_ols {ols:.2f}  N_rev {rev:.2f}")
