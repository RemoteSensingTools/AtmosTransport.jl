"""GEOS-FP C720 time alignment: residual of the tavg HH30 column fluxes of
windows 11-13 of 2021-12-01 against the pressure change of the same hour and of
the hours before and after, per cell and over 24 x 24 blocks.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_fp_lag.py

Needs GEOS_FP_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py).
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *
date = "20211201"; A = areas(720); N = 8.0
Ab = block(np.broadcast_to(A, (6, 720, 720)).copy(), 24)
ps = {h: fp_ps(date, h) for h in range(9, 16)}
for w in (11, 12, 13):
    Fx, Fy = fp_colflux(date, w)
    D = divergence(Fx, Fy)
    for b in (1, 24):
        Ab = block(np.broadcast_to(A, (6, 720, 720)).copy(), b)
        Db = block(D, b) / Ab
        out = []
        for h0 in (w - 1, w, w + 1):
            dp = block((ps[h0 + 1] - ps[h0]) * A, b) / Ab
            out.append(f"dPS[{h0:02d}->{h0+1:02d}] resid {rms(dp + N*Db):7.1f} corr {np.corrcoef(Db.ravel(), -dp.ravel())[0,1]:.3f}")
        print(f"tavg {w:02d}30 block {b:3d}: " + " | ".join(out))
