#!/usr/bin/env python3
"""Side-by-side of two geos_flux_2026_probe_balance.jl JSONs (same day/windows).
usage: python3 -I scripts/diagnostics/heritage/geos_flux_2026_compare_probes.py \
           <probeA.json> <probeB.json> [labelA labelB]
Per window: substeps, pre-balance column residual [Pa/h] (cell/3x3/12x12),
post-balance residual, total balance correction RMS(d)/RMS(native).
Per level (mean over probed windows) and per band: balance correction
RMS(d)/RMS(native); RMS [Pa/h] of the layer dry-mass tendency dm, of the
pre-balance horizontal convergence and of R = dm - hconv = cm[k]-cm[k+1]
(pre and post balance) and the grid-scale part of R (RMS minus 3x3 mean).
"""
import json, sys
import numpy as np
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
la, lb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
wins = sorted(set(a["windows"]) & set(b["windows"]), key=int)
print(f"A={la} ({a['checkout']})\nB={lb} ({b['checkout']})\nwindows {' '.join(wins)}")
print(f"\n{'win':>3} | {'steps':>9} | pre-balance column residual [Pa/h] cell, 3x3, 12x12 (A | B) | post cell (A|B) | balance RMS(d)/RMS (A|B)")
for w in wins:
    x, y = a["windows"][w], b["windows"][w]
    px, py = x["pre_resid_Pa_per_h"], y["pre_resid_Pa_per_h"]
    print(f"{w:>3} | {int(x['steps']):4d} {int(y['steps']):4d} | {px['cell']:8.1f} {px['3x3']:8.1f} {px['12x12']:7.1f} | "
          f"{py['cell']:8.1f} {py['3x3']:8.1f} {py['12x12']:7.1f} | {x['post_resid_Pa_per_h_cell']:.1e} {y['post_resid_Pa_per_h_cell']:.1e} | "
          f"{x['balance_rel_rms_all_levels']:.4f} {y['balance_rel_rms_all_levels']:.4f}")
def lev(d, key, sub=None):
    arr = [np.array(d["windows"][w][key][sub] if sub else d["windows"][w][key]) for w in wins]
    return np.mean(arr, 0)
Nz = int(a["Nz"])
keys = [("balance_rel_rms_per_level", None), ("balance_maxabs_over_rms_per_level", None)] + \
       [("level_continuity_Pa_per_h", s) for s in ("dm", "hconv_pre", "R_pre", "R_pre_rough", "R_post", "R_post_rough")]
cols = {(k, s): (lev(a, k, s), lev(b, k, s)) for k, s in keys}
names = ["bal_rel", "bal_max", "dm", "hconv_pre", "R_pre", "R_pre_rgh", "R_post", "R_post_rgh"]
# L72 bands (k 1-based, TOA first); see geos_flux_2026_compare_runs.py / _compare_binaries.jl
bands = {"pure_pressure(dB<1e-6) k1-41": range(0, 41), "strat_above_UTLS k1-36": range(0, 36),
         "UTLS(80-300) k37-44": range(36, 44), "troposphere k45-72": range(44, 72), "all": range(0, Nz)}
if Nz != 72:
    bands = {"all": range(0, Nz)}
print("\nper level, mean over probed windows; each column A / B  (Pa/h for dm..R_post_rgh)")
print("  k  " + "  ".join(f"{n:>21}" for n in names))
for k in range(Nz):
    print(f"{k+1:3d}  " + "  ".join(f"{cols[c][0][k]:10.4g}/{cols[c][1][k]:<10.4g}" for c in cols))
print("\nband aggregates (RMS over layers; bal_max: max)")
for bn, ks in bands.items():
    ks = list(ks)
    vals = []
    for (c, n) in zip(cols, names):
        f = (lambda v: np.max(v[ks])) if n == "bal_max" else (lambda v: np.sqrt(np.mean(v[ks] ** 2)))
        vals.append(f"{n}={f(cols[c][0]):.4g}/{f(cols[c][1]):.4g}")
    print(f"{bn:30s} " + "  ".join(vals))
