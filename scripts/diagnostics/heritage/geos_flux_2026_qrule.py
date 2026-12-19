"""Face-humidity rule sensitivity, GEOS-IT C180 window 12 of 2021-12-01: per-level
RMS difference of the dry divergence between the centred face humidity and GCHP's
cell rule, an upwind rule, and GCHP's rule with the start-of-window humidity.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_qrule.py

Needs GEOS_IT_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py).
"""
import os
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *
date = "20211201"; w = 12; Nc = 180; N = 8.0; A = areas(Nc)
mfx, mfy, ps0, ps1, a1, i1 = it_window(date, w)
i1.set_auto_mask(False)
q = 0.5 * (i1['QV'][w].astype(np.float64) + i1['QV'][w + 1].astype(np.float64))  # [lev(bottom-up), p, j, i]
q0 = i1['QV'][w].astype(np.float64)

def neighbour_west_south(qk):
    """q of the cell across the west face and the south face of each cell (FV3 tiles)."""
    qw = np.empty_like(qk); qs = np.empty_like(qk)
    qw[:, :, 1:] = qk[:, :, :-1]; qs[:, 1:, :] = qk[:, :-1, :]
    s = np.arange(Nc)
    for (p, e), (qq, eq, rev) in EN.items():
        # the W/S edge eq of panel qq touches the E/N edge e of panel p
        t = Nc - 1 - s if rev else s           # position on p's edge for position s on qq's edge
        cells = qk[p, t, Nc - 1] if e == 'E' else qk[p, Nc - 1, t]
        if eq == 'W':
            qw[qq, :, 0] = cells
        else:
            qs[qq, 0, :] = cells
    return qw, qs

r = lambda x: float(np.sqrt(np.mean(np.square(x))))
print("lev(from sfc) rms q | rms N div_total/A | centred-gchp | centred-upwind | centred-(gchp,start-of-window q) [Pa/h]")
tot = {"c": 0, "g": 0, "u": 0, "g0": 0}
for k in (0, 5, 10, 15, 20, 25, 30, 40, 50, 60):
    qk = q[k]; qw, qs = neighbour_west_south(qk)
    q0k = q0[k]
    Fx, Fy = mfx[k], mfy[k]
    qc_x, qc_y = 0.5 * (qk + qw), 0.5 * (qk + qs)
    qu_x = np.where(Fx > 0, qw, qk); qu_y = np.where(Fy > 0, qs, qk)
    D = lambda fx, fy: N * divergence(fx, fy) / A
    Dt = D(Fx, Fy)
    Dc = D(Fx * (1 - qc_x), Fy * (1 - qc_y))
    Dg = D(Fx * (1 - qk), Fy * (1 - qk))
    Du = D(Fx * (1 - qu_x), Fy * (1 - qu_y))
    Dg0 = D(Fx * (1 - q0k), Fy * (1 - q0k))
    print(f"{k:3d} {r(qk):.2e} | {r(Dt):9.1f} | {r(Dc-Dg):7.2f} | {r(Dc-Du):7.2f} | {r(Dc-Dg0):7.2f}")
