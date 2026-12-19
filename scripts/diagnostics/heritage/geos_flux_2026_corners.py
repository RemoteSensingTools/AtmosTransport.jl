"""Column residual |R| at the 72 panel-corner cells (24 per window, windows 4,
12, 20 of 2021-12-01) against interior cells, GEOS-IT C180 and GEOS-FP C720,
west/south faces, total air.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_corners.py

Needs GEOS_IT_ROOT, GEOS_FP_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py).
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *
date = "20211201"
for src in ("it", "fp"):
    Nc = 180 if src == "it" else 720; A = areas(Nc)
    allc = []; p50 = []; p99 = []; rmsi = []
    for w in (4, 12, 20):
        if src == "it":
            mfx, mfy, ps0, ps1, a1, i1 = it_window(date, w); Fx, Fy = mfx.sum(0), mfy.sum(0)
        else:
            Fx, Fy = fp_colflux(date, w); ps0, ps1 = fp_ps(date, w), fp_ps(date, w + 1)
        R = (ps1 - ps0) + 8.0 * divergence(Fx, Fy) / A
        c = np.abs(np.concatenate([R[:, 0, 0], R[:, 0, -1], R[:, -1, 0], R[:, -1, -1]]))
        allc.append(c); ai = np.abs(R[:, 3:-3, 3:-3]).ravel()
        p50.append(np.percentile(ai, 50)); p99.append(np.percentile(ai, 99)); rmsi.append(rms(ai))
    c = np.concatenate(allc)
    print(f"{src}: 72 corner cells |R| median {np.median(c):.0f}, 90th pct {np.percentile(c,90):.0f}, max {c.max():.0f}, rms {rms(c):.0f} | interior |R| median {np.mean(p50):.0f}, 99th {np.mean(p99):.0f}, rms {np.mean(rmsi):.0f}")
