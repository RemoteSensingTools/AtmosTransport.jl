#!/usr/bin/env python3
"""Data test: are GEOS-IT C180 CTM_A1 MFXC/MFYC dry-air or total-air mass fluxes?

Read-only on the archive. Writes only to <out_dir>.

Test 1: column continuity of dry air on interior cells of every panel.
Test 2: algebraic ratio MFXC / (CX * DELP * A) against face humidity.

Usage (GEOS_IT_ROOT = GEOS-IT C180 archive, YYYYMMDD/GEOSIT.YYYYMMDD.<collection>.C180.nc):

  python3 -I scripts/diagnostics/heritage/geos_flux_2026_basis_test.py t2 <out_dir>
  python3 -I scripts/diagnostics/heritage/geos_flux_2026_basis_test.py summary <out_dir>

`t2` writes <out_dir>/test2_results.json; `summary` prints, per face reading
(E/W faces, x/y direction, DELP·A pairing), the largest deviation from 1 of the
binned median of the humidity-normalized ratio up to q = 0.025. `t1` (test 1)
writes a pickle for a separate analysis that is not kept.
"""
import json, os, re, sys, time
import numpy as np
import netCDF4 as nc

ROOT = os.environ.get('GEOS_IT_ROOT', '')
COEF = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    '..', '..', '..', 'config', 'geos_L72_coefficients.toml')
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else '.'
NC = 180
R_EARTH = 6.371e6          # MAPL_RADIUS
GRAV = 9.80665
N_NOMINAL = 3600.0 / 450.0
# (day, list of A1 window indices). Window t spans I1[t] -> I1[t+1] (t=23 uses next-day I1[0]).
WINDOWS = [('20211201', list(range(24))), ('20211215', [0, 5, 11, 17, 23]), ('20220715', [2, 8, 14, 20])]
T2_WINDOWS = [('20211201', [3, 15]), ('20211215', [11]), ('20220715', [14])]
if os.environ.get('SMOKE'):
    WINDOWS = [('20211201', [3, 4, 5])]
    T2_WINDOWS = [('20211201', [3])]
SL = slice(1, NC - 1)      # interior cells (0-based 1..178): avoids every panel seam

def path(day, coll):
    return f'{ROOT}/{day}/GEOSIT.{day}.{coll}.C180.nc'

def next_day(day):
    import datetime as dt
    d = dt.datetime.strptime(day, '%Y%m%d') + dt.timedelta(days=1)
    return d.strftime('%Y%m%d')

# ---------------------------------------------------------------- hybrid coefficients
def load_ab():
    txt = open(COEF).read()
    def arr(name):
        m = re.search(r'^' + name + r'\s*=\s*\[(.*?)\]', txt, re.S | re.M)
        body = re.sub(r'#.*', '', m.group(1))
        return np.array([float(x) for x in body.replace('\n', ' ').split(',') if x.strip()])
    a, b = arr('a'), arr('b')            # top-down, 73 interfaces
    assert a.size == b.size == 73
    da, db = np.diff(a), np.diff(b)      # top-down layer increments (>=0)
    return a, b, da[::-1].copy(), db[::-1].copy()   # bottom-up layer increments (k=0 surface)

# ---------------------------------------------------------------- GMAO equal-distance grid
def gmao_corners(nc_=NC):
    r = 1 / np.sqrt(3.0)
    a0 = np.arcsin(r)
    s = np.arange(1, nc_ + 2)
    beta = -a0 / nc_ * (nc_ + 2 - 2 * s)
    bb = np.tan(beta) * np.cos(a0)
    X = np.full((nc_ + 1, nc_ + 1), r)
    Bi, Bj = np.meshgrid(bb, bb, indexing='xy')   # [j, i]
    v = np.stack([X, Bi, Bj], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)    # [j, i, 3]

def tri_solid_angle(a, b, c):
    num = np.abs(np.einsum('...i,...i', a, np.cross(b, c)))
    den = 1 + np.einsum('...i,...i', a, b) + np.einsum('...i,...i', b, c) + np.einsum('...i,...i', c, a)
    return 2 * np.arctan2(num, den)

def cell_areas_and_check(lons_p0, lats_p0):
    v = gmao_corners()
    v1, v2, v3, v4 = v[:-1, :-1], v[:-1, 1:], v[1:, 1:], v[1:, :-1]
    area = R_EARTH ** 2 * (tri_solid_angle(v1, v2, v3) + tri_solid_angle(v1, v3, v4))
    c = v1 + v2 + v3 + v4
    c /= np.linalg.norm(c, axis=-1, keepdims=True)
    lon = (np.degrees(np.arctan2(c[..., 1], c[..., 0])) - 10.0) % 360
    lat = np.degrees(np.arcsin(c[..., 2]))
    dlon = np.abs(((lon - lons_p0) + 180) % 360 - 180).max()
    dlat = np.abs(lat - lats_p0).max()
    return area, dlon, dlat

# ---------------------------------------------------------------- readers
class Day:
    def __init__(self, day):
        self.day = day
        self.a1 = nc.Dataset(path(day, 'CTM_A1')); self.i1 = nc.Dataset(path(day, 'CTM_I1'))
        self.s1 = nc.Dataset(path(day, 'A1'))
        for d in (self.a1, self.i1, self.s1):
            d.set_auto_mask(False)
    def close(self):
        for d in (self.a1, self.i1, self.s1):
            d.close()

_days = {}
def getday(day):
    if day not in _days:
        _days[day] = Day(day)
    return _days[day]

def read_endpoint(day, t):
    if t == 24:
        day, t = next_day(day), 0
    d = getday(day)
    ps = d.i1['PS'][t].astype(np.float64) * 100.0           # hPa -> Pa
    qv = d.i1['QV'][t].astype(np.float64)                    # (lev bottom-up, nf, Y, X)
    return ps, qv

def read_flux(day, t):
    d = getday(day)
    return (d.a1['MFXC'][t].astype(np.float64), d.a1['MFYC'][t].astype(np.float64))

# ---------------------------------------------------------------- divergence helpers
# Arrays (lev, nf, Y, X); x along last axis (i), y along axis -2 (j).
# 'E': F[i] sits on the east (+i) face of cell i;   'W': on the west (-i) face.
# 'N': G[j] sits on the north (+j) face of cell j;  'S': on the south (-j) face.
def div_x(F, stag):
    if stag == 'E':
        return F[..., SL, 1:NC - 1] - F[..., SL, 0:NC - 2]
    return F[..., SL, 2:NC] - F[..., SL, 1:NC - 1]

def div_y(G, stag):
    if stag == 'N':
        return G[..., 1:NC - 1, SL] - G[..., 0:NC - 2, SL]
    return G[..., 2:NC, SL] - G[..., 1:NC - 1, SL]

def face_q_x(F, q, stag, mode, q_lit):
    """q at the x-faces carried by F (same shape as F). Face of F[i]:
    E -> between cells i, i+1 ; W -> between cells i-1, i. Wrap-around is only
    used for cells that never enter the interior divergence."""
    if stag == 'E':
        qa, qb = q, np.roll(q, -1, axis=-1)      # left/upwind-if-positive, right
    else:
        qa, qb = np.roll(q, 1, axis=-1), q
    if mode == 'centred':
        return 0.5 * (qa + qb)
    if mode == 'upwind':
        return np.where(F >= 0, qa, qb)
    return q_lit                                  # GCHP literal: same-index cell q

def face_q_y(G, q, stag, mode, q_lit):
    if stag == 'N':
        qa, qb = q, np.roll(q, -1, axis=-2)
    else:
        qa, qb = np.roll(q, 1, axis=-2), q
    if mode == 'centred':
        return 0.5 * (qa + qb)
    if mode == 'upwind':
        return np.where(G >= 0, qa, qb)
    return q_lit

STAGS = [('E', 'N'), ('W', 'S'), ('E', 'S'), ('W', 'N')]
QMODES = ['centred', 'upwind', 'literal']

# ---------------------------------------------------------------- Test 1
def test1():
    a, b, dA, dB = load_ab()
    d0 = getday(WINDOWS[0][0])
    area, dlon, dlat = cell_areas_and_check(d0.a1['lons'][0].astype(float), d0.a1['lats'][0].astype(float))
    A = area[SL, SL]                       # identical on every panel
    W = np.broadcast_to(A, (6,) + A.shape)
    out = {'grid_check_max_dlon_deg': float(dlon), 'grid_check_max_dlat_deg': float(dlat),
           'total_area_check': float(6 * area.sum() / (4 * np.pi * R_EARTH ** 2))}
    print('grid check', out, flush=True)

    recs = []
    Dcache = {}
    def colD(day, t):
        """Column-summed flux divergence for every staggering (Pa m^2 per dyn step)."""
        key = (day, t)
        if key not in Dcache:
            F, G = read_flux(day, t)
            Fs, Gs = F.sum(0), G.sum(0)
            Dcache[key] = {sx + sy: div_x(Fs, sx) + div_y(Gs, sy) for sx, sy in STAGS}
        return Dcache[key]

    for day, wins in WINDOWS:
        for t in wins:
            t0 = time.time()
            ps0, q0 = read_endpoint(day, t)
            ps1, q1 = read_endpoint(day, t + 1)
            dp0 = dA[:, None, None, None] + dB[:, None, None, None] * ps0[None]
            dp1 = dA[:, None, None, None] + dB[:, None, None, None] * ps1[None]
            psd0 = ((1 - q0) * dp0).sum(0); psd1 = ((1 - q1) * dp1).sum(0)
            # level-order test: QV flipped relative to the hybrid layers
            psd0f = ((1 - q0[::-1]) * dp0).sum(0); psd1f = ((1 - q1[::-1]) * dp1).sum(0)
            r = {'day': day, 't': t}
            r['dps_tot'] = (ps1 - ps0)[:, SL, SL]
            r['dps_dry'] = (psd1 - psd0)[:, SL, SL]
            r['dps_dry_qflip'] = (psd1f - psd0f)[:, SL, SL]
            r['pw0'] = (ps0 - psd0)[:, SL, SL]
            F, G = read_flux(day, t)
            qm = 0.5 * (q0 + q1)
            for sx, sy in STAGS:
                key = sx + sy
                r['D_' + key] = colD(day, t)[key] / A
                if key in ('EN', 'WS'):
                    for mode in QMODES:
                        qfx = face_q_x(F, qm, sx, mode, q0)
                        qfy = face_q_y(G, qm, sy, mode, q0)
                        r[f'M_{key}_{mode}'] = (div_x((F * qfx).sum(0), sx) + div_y((G * qfy).sum(0), sy)) / A
                    # wrong level order for q (fluxes bottom-up, q flipped)
                    qfl = qm[::-1]
                    r[f'M_{key}_qflip'] = (div_x((F * face_q_x(F, qfl, sx, 'centred', None)).sum(0), sx)
                                           + div_y((G * face_q_y(G, qfl, sy, 'centred', None)).sum(0), sy)) / A
            # time-shift tests (A1 index t-1 / t+1 of the same day)
            for sh in (-1, 1):
                ts = t + sh
                if 0 <= ts < 24:
                    for key in ('EN', 'WS'):
                        r[f'D_{key}_shift{sh:+d}'] = colD(day, ts)[key] / A
            psm = getday(day).a1['PS'][t].astype(np.float64) * 100.0
            rough = np.zeros_like(psm)
            for ax in (-1, -2):
                for sh in (1, -1):
                    rough = np.maximum(rough, np.abs(psm - np.roll(psm, sh, ax)))
            r['psm'] = psm[:, SL, SL]; r['rough'] = rough[:, SL, SL]
            r['lat'] = getday(day).a1['lats'][:].astype(np.float64)[:, SL, SL]
            s1 = getday(day).s1
            ev = s1['EVAP'][t].astype(float); pr = s1['PRECTOT'][t].astype(float)
            r['EmP'] = (GRAV * (ev - pr) * 3600.0)[:, SL, SL]      # Pa per hour
            # mean DELP check against hybrid reconstruction from endpoint-mean PS
            delp = getday(day).a1['DELP'][t].astype(float)
            dpm = 0.5 * (dp0 + dp1)
            r['delp_rel_err'] = float(np.sqrt(np.mean((delp - dpm) ** 2)) / np.sqrt(np.mean(dpm ** 2)))
            r['delp_rel_err_flip'] = float(np.sqrt(np.mean((delp[::-1] - dpm) ** 2)) / np.sqrt(np.mean(dpm ** 2)))
            r['delp_rel_err_dry'] = float(np.sqrt(np.mean((delp - (1 - qm) * dpm) ** 2)) / np.sqrt(np.mean(dpm ** 2)))
            recs.append({k: (v.astype(np.float32) if isinstance(v, np.ndarray) else v) for k, v in r.items()})
            for k in [k for k in Dcache if k[0] == day and k[1] < t - 1]:
                del Dcache[k]
            print(f'{day} t={t:2d} done in {time.time() - t0:.1f}s', flush=True)
    return recs, W, out

# ---------------------------------------------------------------- statistics
def wrms(x, w):
    return float(np.sqrt(np.sum(w * x.astype(float) ** 2) / np.sum(w)))

def wslope(y, x, w, intercept=True):
    y = y.astype(float).ravel(); x = x.astype(float).ravel(); w = np.asarray(w, float).ravel()
    if intercept:
        xm = np.sum(w * x) / w.sum(); ym = np.sum(w * y) / w.sum()
        return float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
    return float(np.sum(w * x * y) / np.sum(w * x * x))

def wlstsq(y, Xs, w):
    """Weighted multiple regression with intercept; returns coefficients for Xs."""
    sw = np.sqrt(np.asarray(w, float).ravel())
    X = np.column_stack([np.ones_like(sw)] + [x.astype(float).ravel() for x in Xs]) * sw[:, None]
    c, *_ = np.linalg.lstsq(X, y.astype(float).ravel() * sw, rcond=None)
    return c[1:]

def per_window(fn, recs, sel=lambda r: True):
    vals = np.array([fn(r) for r in recs if sel(r)])
    return vals

def summarize(vals):
    vals = np.atleast_2d(np.asarray(vals, float).T).T
    n = vals.shape[0]
    return {'mean': vals.mean(0).tolist(), 'sd_windows': vals.std(0, ddof=1).tolist(),
            'se': (vals.std(0, ddof=1) / np.sqrt(n)).tolist(), 'n': n}

def analyse(recs, W, meta):
    N = N_NOMINAL
    res = dict(meta)
    res['delp_check'] = {k: float(np.mean([r[k] for r in recs])) for k in ('delp_rel_err', 'delp_rel_err_flip', 'delp_rel_err_dry')}
    allw = lambda key: np.concatenate([r[key][None] for r in recs])
    Wall = np.concatenate([W[None]] * len(recs))
    dps_dry, dps_tot = allw('dps_dry'), allw('dps_tot')
    res['rms_dps_dry'] = wrms(dps_dry, Wall); res['rms_dps_tot'] = wrms(dps_tot, Wall)
    res['rms_dpw'] = wrms(dps_tot - dps_dry, Wall)
    res['rms_EmP'] = wrms(allw('EmP'), Wall)
    # staggering table
    stag = {}
    for sx, sy in STAGS:
        key = sx + sy
        D = allw('D_' + key)
        e = {'N_fit_dry': wslope(-dps_dry, D, Wall), 'N_fit_tot': wslope(-dps_tot, D, Wall),
             'rms_R_tot': wrms(dps_tot + N * D, Wall), 'rms_R_A': wrms(dps_dry + N * D, Wall)}
        if key in ('EN', 'WS'):
            for mode in QMODES:
                M = allw(f'M_{key}_{mode}')
                e[f'rms_R_B_{mode}'] = wrms(dps_dry + N * D - N * M, Wall)
                e[f'rms_M_{mode}'] = wrms(N * M, Wall)
            e['rms_R_B_qflip'] = wrms(dps_dry + N * D - N * allw(f'M_{key}_qflip'), Wall)
            e['rms_R_A_psdry_qflip'] = wrms(allw('dps_dry_qflip') + N * D, Wall)
            e['rms_R_A_N1'] = wrms(dps_dry + 1 * D, Wall)
            e['rms_R_A_N3600'] = wrms(dps_dry + 3600 * D, Wall)
            for sh in (-1, 1):
                k = f'D_{key}_shift{sh:+d}'
                sub = [r for r in recs if k in r]
                Ds = np.concatenate([r[k][None] for r in sub]); dd = np.concatenate([r['dps_dry'][None] for r in sub])
                Dc = np.concatenate([r['D_' + key][None] for r in sub])
                Ws = np.concatenate([W[None]] * len(sub))
                e[f'rms_R_A_shift{sh:+d}'] = wrms(dd + N * Ds, Ws)
                e[f'rms_R_A_same_subset_shift{sh:+d}'] = wrms(dd + N * Dc, Ws)
        stag[key] = e
    res['staggering'] = stag

    # discriminators for both plausible staggerings
    disc = {}
    for key in ('EN', 'WS'):
        dk = {}
        for mode in QMODES:
            def f_slopeA(r, mode=mode):
                RA = r['dps_dry'] + N * r['D_' + key]
                return wslope(RA, N * r[f'M_{key}_{mode}'], W)
            dk[f'slope_RA_on_M_{mode}'] = summarize(per_window(f_slopeA, recs))
            dk[f'slope_RA_on_M_{mode}_pooled'] = wslope(dps_dry + N * allw('D_' + key), N * allw(f'M_{key}_{mode}'), Wall)
            # joint fit with N free: dps_dry = -c1*D + c2*M
            def f_joint(r, mode=mode):
                c = wlstsq(r['dps_dry'], [-r['D_' + key], r[f'M_{key}_{mode}']], W)
                return [c[0], c[1], c[1] / c[0]]
            dk[f'joint_c1_c2_ratio_{mode}'] = summarize(per_window(f_joint, recs))
            # same, total-air basis: dps_tot = -c1*D + c3*M + ... (should give c3 ~ 0 if fluxes total)
        def f_tot_pw(r):
            Rt = r['dps_tot'] + N * r['D_' + key]
            return wslope(Rt, r['dps_tot'] - r['dps_dry'], W)
        dk['slope_Rtot_on_dpw'] = summarize(per_window(f_tot_pw, recs))
        dk['slope_Rtot_on_dpw_pooled'] = wslope(dps_tot + N * allw('D_' + key), dps_tot - dps_dry, Wall)
        def f_tot_emp(r):
            Rt = r['dps_tot'] + N * r['D_' + key]
            return wslope(Rt, r['EmP'], W)
        dk['slope_Rtot_on_EmP'] = summarize(per_window(f_tot_emp, recs))
        def f_RA_emp(r):
            RA = r['dps_dry'] + N * r['D_' + key]
            return wslope(RA, r['EmP'], W)
        dk['slope_RA_on_EmP'] = summarize(per_window(f_RA_emp, recs))
        # IAU-like persistence: lag-1 correlation of R_A between consecutive windows
        day1 = [r for r in recs if r['day'] == WINDOWS[0][0]]
        cors, dslopes = [], []
        for r0, r1 in zip(day1[:-1], day1[1:]):
            a0 = (r0['dps_dry'] + N * r0['D_' + key]).ravel().astype(float)
            a1 = (r1['dps_dry'] + N * r1['D_' + key]).ravel().astype(float)
            cors.append(np.corrcoef(a0, a1)[0, 1])
            m0 = N * r0[f'M_{key}_centred']; m1 = N * r1[f'M_{key}_centred']
            dslopes.append(wslope((a1 - a0).reshape(m0.shape), m1 - m0, W))
        dk['lag1_corr_RA'] = summarize(cors)
        dk['slope_dRA_on_dM_consecutive_centred'] = summarize(dslopes)
        # per-panel pooled slopes (centred)
        dk['slope_RA_on_M_centred_by_panel'] = [
            wslope((dps_dry + N * allw('D_' + key))[:, p], N * allw(f'M_{key}_centred')[:, p], Wall[:, p]) for p in range(6)]
        dk['rms_R_A_by_panel'] = [wrms((dps_dry + N * allw('D_' + key))[:, p], Wall[:, p]) for p in range(6)]
        dk['rms_R_B_centred_by_panel'] = [wrms((dps_dry + N * allw('D_' + key) - N * allw(f'M_{key}_centred'))[:, p], Wall[:, p]) for p in range(6)]
        # correlation of R_A with M (how much variance M could explain)
        RA = dps_dry + N * allw('D_' + key); Mc = N * allw(f'M_{key}_centred')
        dk['corr_RA_M_centred'] = float(np.corrcoef(RA.ravel(), Mc.ravel())[0, 1])
        Rt = dps_tot + N * allw('D_' + key)
        dk['corr_Rtot_dpw'] = float(np.corrcoef(Rt.ravel(), (dps_tot - dps_dry).ravel())[0, 1])
        dk['corr_Rtot_EmP'] = float(np.corrcoef(Rt.ravel(), allw('EmP').ravel())[0, 1])
        dk['corr_RA_EmP'] = float(np.corrcoef(RA.ravel(), allw('EmP').ravel())[0, 1])
        # global (interior-area) means
        dk['mean_R_A'] = float(np.sum(Wall * RA) / Wall.sum()); dk['mean_R_tot'] = float(np.sum(Wall * Rt) / Wall.sum())
        dk['mean_EmP'] = float(np.sum(Wall * allw('EmP')) / Wall.sum())
        dk['mean_dpw'] = float(np.sum(Wall * (dps_tot - dps_dry)) / Wall.sum())
        disc[key] = dk
    res['discriminators'] = disc
    return res

# ---------------------------------------------------------------- Test 2
def test2():
    a, b, dA, dB = load_ab()
    d0 = getday(T2_WINDOWS[0][0])
    area, _, _ = cell_areas_and_check(d0.a1['lons'][0].astype(float), d0.a1['lats'][0].astype(float))
    out = {}
    acc = {}
    for day, wins in T2_WINDOWS:
        d = getday(day)
        for t in wins:
            F = d.a1['MFXC'][t].astype(float); CX = d.a1['CX'][t].astype(float)
            G = d.a1['MFYC'][t].astype(float); CY = d.a1['CY'][t].astype(float)
            delp = d.a1['DELP'][t].astype(float)
            ps0, q0 = read_endpoint(day, t); ps1, q1 = read_endpoint(day, t + 1)
            qm = 0.5 * (q0 + q1); psm = 0.5 * (ps0 + ps1)
            for stag in ('E', 'W'):
                for axis, MF, C in (('x', F, CX), ('y', G, CY)):
                    ax = -1 if axis == 'x' else -2
                    if stag == 'E':   # face of index i between i and i+1
                        dl_a, dl_b = delp, np.roll(delp, -1, ax)
                        q_a, q_b = qm, np.roll(qm, -1, ax)
                        ar_a, ar_b = area[None, None], np.roll(area, -1, ax)[None, None]
                        ps_a, ps_b = psm, np.roll(psm, -1, ax)
                    else:             # face of index i between i-1 and i
                        dl_a, dl_b = np.roll(delp, 1, ax), delp
                        q_a, q_b = np.roll(qm, 1, ax), qm
                        ar_a, ar_b = np.roll(area, 1, ax)[None, None], area[None, None]
                        ps_a, ps_b = np.roll(psm, 1, ax), psm
                    up = C >= 0
                    variants = {
                        'samecell': delp * area[None, None],
                        'upwind': np.where(up, dl_a * ar_a, dl_b * ar_b),
                        'centred': 0.5 * (dl_a + dl_b) * 0.5 * (ar_a + ar_b),
                        'downwind': np.where(up, dl_b * ar_b, dl_a * ar_a),
                    }
                    qf = 0.5 * (q_a + q_b)
                    steep = np.abs(ps_a - ps_b)[None] > 1000.0            # >10 hPa PS jump across the face
                    valid = (np.abs(C) > 0.02) & ~np.broadcast_to(steep, C.shape)
                    # drop the wrapped seam row/column
                    inner = np.zeros(C.shape[-2:], bool); inner[2:-2, 2:-2] = True
                    valid &= inner
                    for vname, den in variants.items():
                        ratio = MF / (C * den)
                        key = (stag, axis, vname)
                        acc.setdefault(key, []).append((ratio.astype(np.float32), qf.astype(np.float32), valid))
    # evaluate
    res = {}
    upper = slice(50, 72)       # bottom-up k=50..71: p < ~100 hPa, q ~ few ppm
    lower = slice(0, 20)        # bottom-up k=0..19: lowest ~20 layers (p > ~600 hPa)
    for key, items in acc.items():
        ratio = np.concatenate([x[0][None] for x in items]); qf = np.concatenate([x[1][None] for x in items])
        valid = np.concatenate([x[2][None] for x in items])
        ru = ratio[:, upper][valid[:, upper]]
        med_u = float(np.median(ru)); mad_u = float(np.median(np.abs(ru - med_u)) * 1.4826)
        # per-face reference ratio from the dry upper levels (removes geometry)
        rv = np.where(valid, ratio, np.nan)
        ref = np.nanmedian(rv[:, upper], axis=1, keepdims=True)
        rn = rv / ref
        lev_slopes = []
        allx, ally = [], []
        for k in range(lower.start, lower.stop):
            m = np.isfinite(rn[:, k]) & np.isfinite(ref[:, 0])
            x = qf[:, k][m]; y = rn[:, k][m]
            # robust: clip extreme ratios
            ok = np.abs(y - 1) < 0.2
            x, y = x[ok], y[ok]
            if x.size > 1000 and x.std() > 1e-4:
                lev_slopes.append(np.polyfit(x, y, 1)[0])
                allx.append(x); ally.append(y)
        X = np.concatenate(allx); Y = np.concatenate(ally)
        # binned medians of normalized ratio vs q
        bins = np.array([0, 1e-3, 2e-3, 4e-3, 6e-3, 8e-3, 1.0e-2, 1.2e-2, 1.4e-2, 1.6e-2, 2.0e-2, 3e-2])
        bm = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (X >= lo) & (X < hi)
            if s.sum() > 200:
                bm.append([float(0.5 * (lo + hi)), float(np.median(Y[s])), int(s.sum())])
        if len(bm) >= 2:
            bx = np.array([x[0] for x in bm]); by = np.array([x[1] for x in bm])
            bin_slope = float(np.polyfit(bx, by, 1)[0])
        else:
            bin_slope = float('nan')
        # robust pooled slope via medians of y in q bins (already) + OLS
        res['/'.join(key)] = {
            'upper_median_ratio': med_u, 'upper_robust_sd': mad_u, 'upper_n': int(ru.size),
            'lower_mad_normalized': float(np.median(np.abs(Y - np.median(Y))) * 1.4826),
            'level_slopes_mean': float(np.mean(lev_slopes)) if lev_slopes else float('nan'),
            'level_slopes_sd': float(np.std(lev_slopes, ddof=1)) if len(lev_slopes) > 1 else float('nan'),
            'n_levels': len(lev_slopes),
            'pooled_ols_slope': float(np.polyfit(X, Y, 1)[0]),
            'binned_median_slope': bin_slope, 'bins': bm, 'n_lower': int(X.size)}
    # flipped-level DELP check for the best variant: ratio computed with DELP flipped
    return res

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which == 'summary':
        r = json.load(open(os.path.join(OUTDIR, 'test2_results.json')))
        for key, v in r.items():
            dev = max(abs(b[1] - 1) for b in v['bins'] if b[0] <= 0.025)
            print(f"{key:18s} max |binned median ratio - 1| up to q = 0.025: {100 * dev:.3f} %"
                  f"   (upper-level median {v['upper_median_ratio']:.4f})")
        sys.exit(0)
    if not ROOT:
        sys.exit('set GEOS_IT_ROOT to the GEOS-IT C180 archive')
    results = {}
    if which in ('all', 't1'):
        import pickle
        recs, W, meta = test1()
        pickle.dump((recs, W, meta), open(os.path.join(OUTDIR, 'test1_recs.pkl'), 'wb'), protocol=4)
        results['test1_meta'] = meta   # statistics: analyse_t1.py reads test1_recs.pkl
    if which in ('all', 't2'):
        results['test2'] = test2()
        json.dump(results['test2'], open(os.path.join(OUTDIR, 'test2_results.json'), 'w'), indent=1)
    print(json.dumps(results, indent=1, default=float))
    sys.stdout.flush()
    os._exit(0)
