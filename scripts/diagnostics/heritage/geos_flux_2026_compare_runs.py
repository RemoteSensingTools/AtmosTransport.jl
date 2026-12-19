#!/usr/bin/env python3
"""A/B comparison of two AtmosTransport cubed-sphere snapshot NetCDFs (same
config, different met binaries), plus optional reference runs for the fingering
metric only.

usage: python3 -I scripts/diagnostics/heritage/geos_flux_2026_compare_runs.py
           <runA.nc> <runB.nc> <out_prefix> [--labels A B]
           [--coef geos_L72_coefficients.toml] [--ref label=path ...]

Per tracer (every 5-D variable with dims time, lev, nf, Ydim, Xdim except air
mass) and output time:
  * global tracer mass  sum(chi * air_mass)  for A and B, change since t0 and
    relative A/B difference (with no chemistry this changes only by surface
    flux, identical in A and B);
  * column-mean dry VMR  sum(chi m)/sum(m): RMS, max|.|, mean of B - A;
  * zonal-mean (2 deg latitude bins, air-mass weighted) per layer: RMS and
    max|.| of B - A, per band;
  * per-layer RMS / max|.| of B - A;
  * FINGERING METRIC (scripts/diagnostics/heritage/finger_era5_vs_geos.py,
    omega_tracer_finger_and_mass.py): over SH cells (lat < -30) of each panel's
    interior, |Lap|RMS = sqrt(mean((f - mean of 4 neighbours)^2)) and
    rel = |Lap|RMS / std(f), per layer; band values = mean over the layers of
    the band (the repo's "UTLS" band is 80-300 hPa at ps = 1000 hPa).
Bands (layers, k = 1 TOA): pure-pressure (dB < 1e-6, k 1..41), stratosphere
above the UTLS (p < 80 hPa, k 1..36), UTLS (80-300 hPa, k 37..44), troposphere
(p > 300 hPa, k 45..72); pressures from the L72 A/B at ps = 1000 hPa.
"""
import argparse, json, os, re
import numpy as np
from netCDF4 import Dataset

ap = argparse.ArgumentParser()
ap.add_argument("runA"); ap.add_argument("runB"); ap.add_argument("out")
ap.add_argument("--labels", nargs=2, default=["A", "B"])
ap.add_argument("--coef", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                "..", "..", "..", "config", "geos_L72_coefficients.toml"))
ap.add_argument("--ref", action="append", default=[])
args = ap.parse_args()

def grab(text, name):
    m = re.search(r"(?m)^\s*%s\s*=\s*\[(.*?)\]" % name, text, re.S)
    return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))])
txt = open(args.coef).read(); A = grab(txt, "a"); B = grab(txt, "b"); NZ = len(A) - 1
pmid = 0.5 * (A[:-1] + A[1:] + (B[:-1] + B[1:]) * 1e5) / 100
dB = B[1:] - B[:-1]
BANDS = {
    "pure_pressure(dB<1e-6)": np.where(dB < 1e-6)[0],
    "strat_above_UTLS(p<80)": np.where(pmid < 80)[0],
    "UTLS(80-300hPa)": np.where((pmid >= 80) & (pmid <= 300))[0],
    "troposphere(p>300)": np.where(pmid > 300)[0],
    "all": np.arange(NZ),
}

class Run:
    def __init__(self, path):
        self.ds = Dataset(path)
        v = self.ds.variables
        self.time = np.asarray(v["time"][:], float)
        self.lat = np.asarray(v["lats"][:], float)
        self.tracers = [n for n, x in v.items()
                        if x.dimensions == ("time", "lev", "nf", "Ydim", "Xdim") and not n.startswith("air_mass")]
        am0 = np.asarray(v["air_mass_per_area"][0, :, 0, 90, 90], float)
        self.flip = am0[0] > am0[-1]        # make k = 0 the TOA layer
    def get(self, name, t):
        x = np.asarray(self.ds.variables[name][t], np.float64)
        return x[::-1] if self.flip else x

REGIONS = {"SH": lambda la: la < -30.0, "TR": lambda la: np.abs(la) <= 30.0, "NH": lambda la: la > 30.0}
def lap_stats(f, lat, region="SH"):
    """f (nf,Y,X) -> |Lap|RMS, std over the region's panel-interior cells"""
    laps, vals = [], []
    for p in range(6):
        g = f[p]; m = REGIONS[region](lat[p])
        lap = g[1:-1, 1:-1] - 0.25 * (g[1:-1, 2:] + g[1:-1, :-2] + g[2:, 1:-1] + g[:-2, 1:-1])
        ms = m[1:-1, 1:-1]
        laps.append(lap[ms]); vals.append(g[1:-1, 1:-1][ms])
    laps = np.concatenate(laps); vals = np.concatenate(vals)
    return np.sqrt(np.mean(laps ** 2)), np.std(vals)

def finger_profile(run, tr, t, region="SH"):
    f = run.get(tr, t)
    out = np.array([lap_stats(f[k], run.lat, region) for k in range(f.shape[0])])
    return out[:, 0], out[:, 0] / np.where(out[:, 1] > 0, out[:, 1], np.nan)

LATB = np.arange(-90, 91, 2.0)
def zonal_mean(chi, m, lat):
    idx = np.clip(np.digitize(lat.ravel(), LATB) - 1, 0, len(LATB) - 2)
    zm = np.zeros((chi.shape[0], len(LATB) - 1))
    for k in range(chi.shape[0]):
        num = np.bincount(idx, (chi[k] * m[k]).ravel(), minlength=len(LATB) - 1)
        den = np.bincount(idx, m[k].ravel(), minlength=len(LATB) - 1)
        zm[k] = num / np.where(den > 0, den, np.nan)
    return zm

ra, rb = Run(args.runA), Run(args.runB)
la, lb = args.labels
assert np.array_equal(ra.time, rb.time), "time axes differ"
assert ra.flip == rb.flip
refs = [(s.split("=", 1)[0], Run(s.split("=", 1)[1])) for s in args.ref]
res = {"runA": args.runA, "runB": args.runB, "labels": [la, lb], "time_hours_since_2000": ra.time.tolist(),
       "bands": {b: [int(ks[0]) + 1, int(ks[-1]) + 1] for b, ks in BANDS.items()},
       "pmid_hPa": pmid.tolist(), "tracers": {}}
lines = []
def pr(s=""):
    print(s); lines.append(s)
pr(f"A = {la}: {args.runA}\nB = {lb}: {args.runB}")
pr("bands (1-based layers, k=1 TOA): " + "; ".join(f"{b} k{ks[0]+1}..{ks[-1]+1} ({pmid[ks[0]]:.2f}..{pmid[ks[-1]]:.2f} hPa)" for b, ks in BANDS.items()))
nt = len(ra.time)
for tr in ra.tracers:
    if tr not in rb.tracers:
        continue
    R = {"t": {}}
    pr(f"\n================ tracer {tr} ================")
    pr(f"{'t[h]':>6} {'mass A':>16} {'mass B':>16} {'(B-A)/A':>10} {'dA/A0':>10} {'dB/B0':>10} | col-mean B-A: {'rms':>9} {'max':>9} {'mean':>9} | zonal-mean B-A rms {'max':>9} | layer B-A rms max")
    m0A = m0B = None
    for t in range(nt):
        ca, cb = ra.get(tr, t), rb.get(tr, t)
        ma, mb = ra.get("air_mass", t), rb.get("air_mass", t)
        MA, MB = float(np.sum(ca * ma)), float(np.sum(cb * mb))
        if t == 0: m0A, m0B = MA, MB
        colA = np.sum(ca * ma, 0) / np.sum(ma, 0); colB = np.sum(cb * mb, 0) / np.sum(mb, 0)
        dcol = colB - colA
        zA, zB = zonal_mean(ca, ma, ra.lat), zonal_mean(cb, mb, rb.lat); dz = zB - zA
        dl = cb - ca
        lay_rms = np.sqrt(np.mean(dl.reshape(NZ, -1) ** 2, 1)); lay_max = np.max(np.abs(dl.reshape(NZ, -1)), 1)
        lapA, relA = finger_profile(ra, tr, t); lapB, relB = finger_profile(rb, tr, t)
        rec = {"massA": MA, "massB": MB, "mass_rel_diff": (MB - MA) / MA,
               "massA_change_rel": (MA - m0A) / m0A, "massB_change_rel": (MB - m0B) / m0B,
               "col_diff_rms": float(np.sqrt(np.mean(dcol ** 2))), "col_diff_max": float(np.max(np.abs(dcol))),
               "col_diff_mean": float(np.mean(dcol)),
               "zonal_diff_rms_per_layer": np.sqrt(np.nanmean(dz ** 2, 1)).tolist(),
               "zonal_diff_max_per_layer": np.nanmax(np.abs(dz), 1).tolist(),
               "layer_diff_rms": lay_rms.tolist(), "layer_diff_max": lay_max.tolist(),
               "lap_rms_A": lapA.tolist(), "lap_rms_B": lapB.tolist(), "lap_rel_A": relA.tolist(), "lap_rel_B": relB.tolist(),
               "band": {}}
        for b, ks in BANDS.items():
            rec["band"][b] = {"lap_rms_A": float(np.mean(lapA[ks])), "lap_rms_B": float(np.mean(lapB[ks])),
                              "lap_rel_A": float(np.nanmean(relA[ks])), "lap_rel_B": float(np.nanmean(relB[ks])),
                              "layer_diff_rms": float(np.sqrt(np.mean(lay_rms[ks] ** 2))),
                              "layer_diff_max": float(np.max(lay_max[ks])),
                              "zonal_diff_rms": float(np.sqrt(np.nanmean(dz[ks] ** 2))),
                              "zonal_diff_max": float(np.nanmax(np.abs(dz[ks])))}
        R["t"][str(ra.time[t])] = rec
        pr(f"{ra.time[t] - ra.time[0]:6.1f} {MA:16.9e} {MB:16.9e} {rec['mass_rel_diff']:10.2e} {rec['massA_change_rel']:10.2e} "
           f"{rec['massB_change_rel']:10.2e} | {rec['col_diff_rms']:9.2e} {rec['col_diff_max']:9.2e} {rec['col_diff_mean']:9.2e} | "
           f"{float(np.sqrt(np.nanmean(dz ** 2))):9.2e} {float(np.nanmax(np.abs(dz))):9.2e} | {float(np.sqrt(np.mean(dl ** 2))):9.2e} {float(np.max(np.abs(dl))):9.2e}")
    pr(f"\n-- fingering |Lap|RMS (A / B) per output time, band means --")
    pr(f"{'t[h]':>6} " + " ".join(f"{b.split('(')[0]:>27}" for b in BANDS))
    for t in range(nt):
        x = R["t"][str(ra.time[t])]["band"]
        pr(f"{ra.time[t] - ra.time[0]:6.1f} " + " ".join(f"{x[b]['lap_rms_A']:13.4e}/{x[b]['lap_rms_B']:<13.4e}" for b in BANDS))
    pr(f"\n-- fingering per output time, band means, by region (SH lat<-30, TR |lat|<=30, NH lat>30): |Lap|RMS A/B and rel A/B --")
    for reg in REGIONS:
        pr(f"  region {reg}")
        pr(f"{'t[h]':>6} " + " ".join(f"{b.split('(')[0]:>44}" for b in BANDS if b != "all"))
        for t in range(nt):
            if reg == "SH":
                lA, rA_ = np.array(R["t"][str(ra.time[t])]["lap_rms_A"]), np.array(R["t"][str(ra.time[t])]["lap_rel_A"])
                lB, rB_ = np.array(R["t"][str(ra.time[t])]["lap_rms_B"]), np.array(R["t"][str(ra.time[t])]["lap_rel_B"])
            else:
                lA, rA_ = finger_profile(ra, tr, t, reg); lB, rB_ = finger_profile(rb, tr, t, reg)
            reg_rec = {b: {"lap_rms_A": float(np.mean(lA[ks])), "lap_rms_B": float(np.mean(lB[ks])),
                           "lap_rel_A": float(np.nanmean(rA_[ks])), "lap_rel_B": float(np.nanmean(rB_[ks]))}
                       for b, ks in BANDS.items()}
            R["t"][str(ra.time[t])].setdefault("region_band", {})[reg] = reg_rec
            pr(f"{ra.time[t] - ra.time[0]:6.1f} " + " ".join(
                f"{reg_rec[b]['lap_rms_A']:10.3e}/{reg_rec[b]['lap_rms_B']:<10.3e}{reg_rec[b]['lap_rel_A']:6.3f}/{reg_rec[b]['lap_rel_B']:<6.3f}"
                for b in BANDS if b != "all"))
    tl = str(ra.time[-1]); last = R["t"][tl]
    pr(f"\n-- fingering metric (SH lat<-30, panel interior) at t = +{ra.time[-1] - ra.time[0]:.0f} h, band means over layers --")
    pr(f"{'band':26s} {'|Lap|RMS A':>12} {'|Lap|RMS B':>12} {'B/A':>7} {'rel A':>8} {'rel B':>8} | {'layer B-A rms':>13} {'max':>9} | {'zonal B-A rms':>13} {'max':>9}")
    for b in BANDS:
        x = last["band"][b]
        pr(f"{b:26s} {x['lap_rms_A']:12.4e} {x['lap_rms_B']:12.4e} {x['lap_rms_B'] / x['lap_rms_A'] if x['lap_rms_A'] > 0 else np.nan:7.3f} "
           f"{x['lap_rel_A']:8.4f} {x['lap_rel_B']:8.4f} | {x['layer_diff_rms']:13.4e} {x['layer_diff_max']:9.2e} | {x['zonal_diff_rms']:13.4e} {x['zonal_diff_max']:9.2e}")
    pr(f"\n-- per layer at t = +{ra.time[-1] - ra.time[0]:.0f} h: |Lap|RMS A, B, B/A, rel A, rel B, layer B-A rms, zonal B-A rms --")
    for k in range(NZ):
        a, b_ = last["lap_rms_A"][k], last["lap_rms_B"][k]
        pr(f"k{k+1:2d} {pmid[k]:9.3f} hPa {'P' if dB[k] < 1e-6 else ' '} {a:11.4e} {b_:11.4e} {b_ / a if a > 0 else np.nan:7.3f} "
           f"{last['lap_rel_A'][k]:8.4f} {last['lap_rel_B'][k]:8.4f} {last['layer_diff_rms'][k]:11.4e} {last['zonal_diff_rms_per_layer'][k]:11.4e}")
    if refs:
        pr(f"\n-- reference runs, fingering band means (|Lap|RMS, rel) at matched times --")
        for lab, rr in refs:
            if tr not in rr.tracers:
                continue
            for t in range(nt):
                hit = np.where(np.isclose(rr.time, ra.time[t]))[0]
                if len(hit) == 0 or not (t == nt // 2 or (t > 0 and (ra.time[t] - ra.time[0]) % 24 == 0)):
                    continue
                for reg in REGIONS:
                    lr, rl = finger_profile(rr, tr, int(hit[0]), reg)
                    R.setdefault("refs", {}).setdefault(lab, {}).setdefault(reg, {})[str(ra.time[t])] = {
                        b: [float(np.mean(lr[ks])), float(np.nanmean(rl[ks]))] for b, ks in BANDS.items()}
                    pr(f"{lab:12s} {reg} t=+{ra.time[t] - ra.time[0]:4.0f} h: " + "  ".join(
                        f"{b.split('(')[0]}={np.mean(lr[ks]):.3e}/{np.nanmean(rl[ks]):.3f}" for b, ks in BANDS.items()))
    res["tracers"][tr] = R
json.dump(res, open(args.out + ".json", "w"))
open(args.out + ".txt", "w").write("\n".join(lines) + "\n")
print("wrote", args.out + ".json", args.out + ".txt")
