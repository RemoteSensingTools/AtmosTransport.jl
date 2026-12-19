"""Per-level divergence and implied vertical mass flux, W/S (FV3) vs E/N (old) faces,
GEOS-IT C180, total air; compared with the archived 3-h mean A3dyn OMEGA
(windows 0-2 of 2021-12-01 against A3dyn record 0). Prints every third layer,
then the statistics over all pure-pressure layers.

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_strat_test.py [profiles.npz]

Needs GEOS_IT_ROOT and GEOS_FLUX_AREAS (see geos_flux_2026_colres.py); writes the
interior profiles to profiles.npz when given.
"""
import os
import sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geos_flux_2026_colres import *

date = "20211201"; Nc = 180; N = 8.0
A = areas(Nc)
ak, bk = l72_coefficients()  # top-down, 73
dA = np.diff(ak); dB = np.diff(bk)
pure = np.where(dB == 0)[0]
print(f"pure-pressure layers (top-down index): 0..{pure.max()}  (bottom edge p = {ak[pure.max()+1]/100:.1f} hPa)")


def per_level_div_ws(Fx, Fy):
    """Per-level outflow divergence (top-down levels) with FV3 W/S faces; Fx [k,p,j,i]."""
    return np.stack([divergence(Fx[k], Fy[k]) for k in range(Fx.shape[0])])


def per_level_div_en(Fx, Fy):
    """Old reading: MFXC[i] on the east face. Interior only (seam faces set to NaN)."""
    D = np.full(Fx.shape, np.nan)
    D[:, :, 1:, 1:] = (Fx[:, :, 1:, 1:] - Fx[:, :, 1:, :-1]) + (Fy[:, :, 1:, 1:] - Fy[:, :, :-1, 1:])
    return D


def window(w):
    mfx, mfy, ps0, ps1, a1, i1 = it_window(date, w)
    Fx = mfx[::-1]; Fy = mfy[::-1]                         # -> top-down
    dp0 = dA[:, None, None, None] + dB[:, None, None, None] * ps0[None]
    dp1 = dA[:, None, None, None] + dB[:, None, None, None] * ps1[None]
    return Fx, Fy, dp1 - dp0


def implied_cm(dDELP, D):
    """Downward interface mass flux [Pa/h] from the top: cm_{k+1/2} = cm_{k-1/2} - dDELP_k - N D_k/A."""
    tend = -dDELP - N * D / A
    return np.cumsum(tend, axis=0)  # interfaces 1..72 (bottom edges of layers k)


sl = (slice(None), slice(None), slice(3, -3), slice(3, -3))  # interior, all panels
cmws = 0; cmen = 0; stats = []
for w in (0, 1, 2):
    Fx, Fy, dd = window(w)
    Dws = per_level_div_ws(Fx, Fy); Den = per_level_div_en(Fx, Fy)
    Dx_only = np.full(Fx.shape, np.nan); Dx_only[:, :, :, :-1] = Fx[:, :, :, 1:] - Fx[:, :, :, :-1]
    cmws = cmws + implied_cm(dd, Dws) / 3; cmen = cmen + implied_cm(dd, np.nan_to_num(Den)) / 3
    stats.append((N * Dws / A, N * Den / A, N * Dx_only / A, dd))

d3 = nc.Dataset(f"{IT}/{date}/GEOSIT.{date}.A3dyn.C180.nc"); d3.set_auto_mask(False)
om = d3['OMEGA'][0].astype(np.float64)[::-1] * 3600.0  # Pa/h, top-down, layer mid, 00-03 UTC mean
# interface -> layer mid: mean of top and bottom interface of layer k
cm_ws_full = np.concatenate([np.zeros((1,) + cmws.shape[1:]), cmws])
cm_en_full = np.concatenate([np.zeros((1,) + cmen.shape[1:]), cmen])
om_ws = 0.5 * (cm_ws_full[:-1] + cm_ws_full[1:]); om_en = 0.5 * (cm_en_full[:-1] + cm_en_full[1:])

pmid = 0.5 * (ak[:-1] + ak[1:]) + 0.5 * (bk[:-1] + bk[1:]) * 1.0e5
print("k  p_mid[hPa] B=0 | rms N*divx/A  rms N*div/A W/S  rms N*div/A E/N  E/N:W/S | rms dDELP | rms OMEGA  rms w_impl W/S  E/N | corr(OMEGA, W/S)  corr(OMEGA, E/N)")
for k in list(range(0, 72, 3)) + [71]:
    sx = np.sqrt(np.nanmean(np.concatenate([np.square(s[2][k][sl[1:]]).ravel() for s in stats])))
    sw = np.sqrt(np.mean(np.concatenate([np.square(s[0][k][sl[1:]]).ravel() for s in stats])))
    se = np.sqrt(np.nanmean(np.concatenate([np.square(s[1][k][sl[1:]]).ravel() for s in stats])))
    sd = np.sqrt(np.mean(np.concatenate([np.square(s[3][k]).ravel() for s in stats])))
    o = om[k][sl[1:]].ravel(); a = om_ws[k][sl[1:]].ravel(); b = om_en[k][sl[1:]].ravel()
    print(f"{k:2d} {pmid[k]/100:9.2f}  {'y' if dB[k]==0 else 'n'} | {sx:12.1f} {sw:14.2f} {se:16.1f} {se/sw:8.1f} | {sd:8.2f} | {rms(o):8.2f} {rms(a):12.2f} {rms(b):9.1f} | {np.corrcoef(o,a)[0,1]:8.3f} {np.corrcoef(o,b)[0,1]:15.3f}")

# All pure-pressure layers: correlation with OMEGA, and the vertical mass flux the
# old reading added, RMS(w_EN - w_WS) / RMS(w_WS), over the panel interior.
cw = []; ce = []; spurious = []
for k in pure:
    o = om[k][sl[1:]].ravel(); a = om_ws[k][sl[1:]].ravel(); b = om_en[k][sl[1:]].ravel()
    cw.append(np.corrcoef(o, a)[0, 1]); ce.append(np.corrcoef(o, b)[0, 1]); spurious.append(rms(b - a) / rms(a))
print(f"all {len(pure)} pure-pressure layers: corr(OMEGA, W/S) {min(cw):.4f}-{max(cw):.4f}, "
      f"corr(OMEGA, E/N) {min(ce):.4f}-{max(ce):.4f}, RMS(w_EN - w_WS)/RMS(w_WS) {min(spurious):.3f}-{max(spurious):.3f}")
if len(sys.argv) > 1:
    np.savez_compressed(sys.argv[1], om=om[(slice(None),)+sl[1:]], om_ws=om_ws[(slice(None),)+sl[1:]],
                        om_en=om_en[(slice(None),)+sl[1:]], pmid=pmid)
