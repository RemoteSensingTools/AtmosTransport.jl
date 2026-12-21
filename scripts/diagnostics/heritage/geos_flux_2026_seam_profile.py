"""Column residual of GEOS native fluxes (west/south faces, total air) by row
distance from each seam, both sides, windows 4, 12, 20 of 2021-12-01, corners
excluded.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_seam_profile.py it|fp

Needs GEOS_IT_ROOT or GEOS_FP_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py).
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *
src = sys.argv[1]; date = "20211201"
Nc = 180 if src == "it" else 720
A = areas(Nc); N = 8.0
acc = {}
wins = (4, 12, 20)
for w in wins:
    if src == "it":
        mfx, mfy, ps0, ps1, a1, i1 = it_window(date, w); Fx, Fy = mfx.sum(0), mfy.sum(0)
    else:
        Fx, Fy = fp_colflux(date, w); ps0, ps1 = fp_ps(date, w), fp_ps(date, w + 1)
    R = (ps1 - ps0) + N * divergence(Fx, Fy) / A
    for (p, e), (q, eq, rev) in EN.items():
        s = slice(Nc // 10, Nc - Nc // 10)   # avoid corners
        prof = []
        for d in range(12, -1, -1):          # p side, d rows from seam
            prof.append(np.mean(np.square(R[p, s, Nc - 1 - d] if e == 'E' else R[p, Nc - 1 - d, s])))
        for d in range(0, 13):               # q side
            prof.append(np.mean(np.square(R[q, s, d] if eq == 'W' else R[q, d, s])))
        acc.setdefault((p, e, q, eq), []).append(prof)
    acc.setdefault('interior', []).append(np.mean(np.square(R[:, 5:-5, 5:-5])))
print(f"{src}: interior RMS {np.sqrt(np.mean(acc['interior'])):.0f}; RMS by row distance from seam, E/N side d=12..0 | W/S side d=0..12 (windows {wins}, corners excluded)")
tot = 0
for k, v in acc.items():
    if k == 'interior': continue
    prof = np.sqrt(np.mean(v, axis=0)); tot = tot + np.mean(v, axis=0)
    p, e, q, eq = k
    print(f"P{p+1}{e}/P{q+1}{eq}: " + " ".join(f"{x:4.0f}" for x in prof[:13]) + " || " + " ".join(f"{x:4.0f}" for x in prof[13:]))
prof = np.sqrt(tot / 12)
print("ALL seams : " + " ".join(f"{x:4.0f}" for x in prof[:13]) + " || " + " ".join(f"{x:4.0f}" for x in prof[13:]))
