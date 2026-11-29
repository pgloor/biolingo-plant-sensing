#!/usr/bin/env python3
"""
sham_replication.py — Sham-controlled replication of Study 1 (sensors-4677705, revision).

Inputs
  --log      sham_replication_log.csv   1 Hz log written by the Mac app (FER valence/arousal, Polar HR/RMSSD,
                                        SCD41 CO2, SGP40 VOC, camera motion energy, face displacement, swap flag,
                                        and the 1-s means of the two AD8232 units)
  --raw10hz  directory of YYYYMMDD.npz   10 Hz bin means rebuilt from the stored 100 Hz raw stream of both
                                        units (raw_to_10hz.py). Channel labels in the raw stream are per UNIT:
                                        'plant' = SGP40 unit, 'sham' = SCD41 unit, independent of the swap.

Pipeline (as reported in Section 3.9 of the revised manuscript)
  1. Pulse-free 1 Hz series: 10 Hz means -> 4th-order zero-phase Butterworth low-pass 0.1 Hz -> 1 Hz.
     This removes the 0.2 Hz SCD41 current-pulse artefact that aliases into slow bands when 100 Hz data are
     averaged to 1 s.
  2. Role assignment: before 22 Nov 2026 19:04 the Kalanchoe was on the SGP40 unit, afterwards on the SCD41 unit
     (electrode cables crossed). 'plant'/'sham' below always refer to the ROLE.
  3. Exclusions: logged setup periods, the 30 min around the swap, rails (<100 or >3200 mV) and steps
     (|10-s median jump| > 100 mV, +-60 s), frozen FER (valence constant >= 60 s).
  4. Segments: runs >= 1 h without gaps > 30 s in both channels, never spanning the swap.
  5. Features: B2 = Hilbert envelope of the 44–75 s band (2nd-order Butterworth band-pass, zero-phase),
     detrended with a centred 30-min running median; HR, CO2, VOC detrended the same way.
  6. Statistics: per-segment Pearson r, pooled by Fisher z weighted by valid seconds; p-values from
     300–500 circular shifts of the outcome series within each segment (autocorrelation-preserving null);
     95% CIs from a day-block bootstrap (2000 draws); lag grids searched INSIDE the null for the mediation test.

Outputs: sham_results.json, fig_sham_swap.png (Figure 11), per-segment table.
"""
import argparse, glob, json, datetime as dt
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="data/sham_replication_log.csv")
ap.add_argument("--raw10hz", default="data/sham_raw10hz")
ap.add_argument("--out", default="analysis")
ap.add_argument("--nshift", type=int, default=500)
ap.add_argument("--nboot", type=int, default=2000)
args = ap.parse_args()
import os; os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 1. pulse-free 1 Hz series from 10 Hz raw
sos_lp = butter(4, 0.1, btype="low", fs=10, output="sos")
series = {"sgp": [], "scd": []}
for f in sorted(glob.glob(os.path.join(args.raw10hz, "*.npz"))):
    z = np.load(f)
    for ch, unit in [("plant", "sgp"), ("sham", "scd")]:
        if ch + "_mv" not in z: continue
        x = z[ch + "_mv"].astype(float); t0 = int(z[ch + "_t0"])
        s = pd.Series(x).interpolate(limit=20, limit_area="inside")       # bridge gaps <= 2 s
        ok = s.notna().values; y = np.full(len(s), np.nan)
        run = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in zip(run[::2], run[1::2]):
            if b - a > 300: y[a:b] = sosfiltfilt(sos_lp, s.values[a:b])
        k = np.arange(0, len(y), 10)
        idx = pd.to_datetime([dt.datetime.utcfromtimestamp(t0 + i // 10) for i in k])   # naive local clock
        series[unit].append(pd.Series(y[k], index=idx))
C = pd.DataFrame({u: pd.concat(v) for u, v in series.items()}); C = C[~C.index.duplicated()]

# ---------------------------------------------------------------- 2. log + role assignment
d = pd.read_csv(args.log, low_memory=False)
d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
for c in ["ecg2_mv", "sham_mv", "co2", "voc_index", "hr_bpm", "rmssd", "valence", "arousal",
          "motion_energy", "face_dx", "face_dy", "swap", "temperature", "humidity"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.drop_duplicates("timestamp").set_index("timestamp").sort_index()
d["swap"] = d["swap"].fillna(0)
# replace the app's 1-s means by the pulse-free series (per unit), then assign roles
d["sgp"] = C["sgp"].reindex(d.index).values; d["scd"] = C["scd"].reindex(d.index).values
d["plant"] = np.where(d.swap == 1, d["scd"], d["sgp"]); d["sham"] = np.where(d.swap == 1, d["sgp"], d["scd"])
d["face"] = d["emotion"].fillna("none").ne("none")
d.loc[~d.face, ["valence", "arousal"]] = np.nan

# ---------------------------------------------------------------- 3. exclusions
excl = [("2026-11-07 00:00", "2026-11-07 15:05"),   # setup
        ("2026-11-15 17:00", "2026-11-15 17:55"),   # setup / rails
        ("2026-11-16 11:15", "2026-11-16 17:50"),   # setup / rails
        ("2026-11-22 18:55", "2026-11-22 19:25")]   # cable swap + settling
for a, b in excl: d.loc[a:b, ["plant", "sham"]] = np.nan
for ch in ["plant", "sham"]:
    x = d[ch].copy(); x[(x < 100) | (x > 3200)] = np.nan
    m = x.rolling(10, min_periods=5).median(); jump = m.diff(10).abs() > 100
    bad = jump.astype(float).rolling(121, center=True, min_periods=1).max() > 0
    x[bad] = np.nan; d[ch] = x

# ---------------------------------------------------------------- 4. segments
segs = []
for day, g in d.groupby(d.index.date):
    g = g.resample("1s").mean(numeric_only=True)
    g[["plant", "sham"]] = g[["plant", "sham"]].interpolate(limit=30, limit_area="inside")
    ok = g.plant.notna() & g.sham.notna()
    g["swap"] = g["swap"].ffill().bfill().round()
    run = ((ok != ok.shift()) | (g.swap != g.swap.shift())).cumsum()
    for _, r in g[ok].groupby(run[ok]):
        if len(r) < 3600: continue
        segs.append(r.interpolate(limit=30))

# ---------------------------------------------------------------- 5. features
sos_b2 = butter(2, [1 / 75, 1 / 44], btype="band", fs=1, output="sos")
def detr(x): return x - pd.Series(x).rolling(1800, center=True, min_periods=300).median().values
S = []
for k, r in enumerate(segs):
    r = r.copy()
    v = r["valence"]
    frozen = v.rolling(60, min_periods=60).std().fillna(1).eq(0).astype(float).rolling(60, min_periods=1).max().shift(-59).fillna(0) > 0
    r.loc[frozen, "valence"] = np.nan
    s = {"seg": k, "day": str(r.index[0].date()), "swap": int(round(r.swap.mean())), "n": len(r),
         "start": str(r.index[0]), "end": str(r.index[-1]), "frozen_s": int(frozen.sum())}
    for ch, n in [("plant", "P"), ("sham", "S")]:
        x = r[ch].interpolate().bfill().ffill().values
        env = np.abs(hilbert(sosfiltfilt(sos_b2, x - x.mean())))
        s[n] = detr(x); s[n + "B2"] = detr(env); s[n + "B2_amp"] = float(np.median(env))
    for c, n in [("hr_bpm", "hr"), ("co2", "co2"), ("voc_index", "voc")]:
        x = r[c].interpolate(limit=60).values; s[n] = detr(x)
    s["val"] = r["valence"].values.astype(float)
    mot = r.motion_energy.values.astype(float); fdx = np.hypot(r.face_dx.astype(float), r.face_dy.astype(float)).values
    tmp = detr(r["temperature"].interpolate(limit=600).bfill().ffill().values.astype(float)); rh = detr(r["humidity"].interpolate(limit=600).bfill().ffill().values.astype(float))
    for src in ["val", "hr"]:
        vv = s[src].copy(); m = np.isfinite(vv) & np.isfinite(mot) & np.isfinite(fdx); vr = np.full_like(vv, np.nan)
        if m.sum() > 100:
            X = np.column_stack([np.ones(m.sum()), mot[m], fdx[m]]); vr[m] = vv[m] - X @ np.linalg.lstsq(X, vv[m], rcond=None)[0]
        s[src + "_nomot"] = vr
        m2 = np.isfinite(vv) & np.isfinite(tmp) & np.isfinite(rh); ve = np.full_like(vv, np.nan)
        if m2.sum() > 100:
            X = np.column_stack([np.ones(m2.sum()), tmp[m2], rh[m2]]); ve[m2] = vv[m2] - X @ np.linalg.lstsq(X, vv[m2], rcond=None)[0]
        s[src + "_noenv"] = ve
    # environment partialled out of the plant/sham envelopes as well
    for n in ["P", "S"]:
        y = s[n + "B2"]; m3 = np.isfinite(y) & np.isfinite(tmp) & np.isfinite(rh); ye = np.full_like(y, np.nan)
        X = np.column_stack([np.ones(m3.sum()), tmp[m3], rh[m3]]); ye[m3] = y[m3] - X @ np.linalg.lstsq(X, y[m3], rcond=None)[0]
        s[n + "B2_noenv"] = ye
    S.append(s)
print(f"{len(S)} segments; recording h = {sum(s['n'] for s in S)/3600:.1f}; face h = {sum(np.isfinite(s['val']).sum() for s in S)/3600:.1f}")

# ---------------------------------------------------------------- 6. statistics
def lc(x, y, L):
    if L > 0: x, y = x[:-L], y[L:]
    elif L < 0: x, y = x[-L:], y[:L]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 600: return np.nan, 0
    return np.corrcoef(x[m], y[m])[0, 1], int(m.sum())
def pooled(X, Y, L, sub, sh=None):
    zs, ws = [], []
    for i in sub:
        s = S[i]; y = s[Y] if sh is None else np.roll(s[Y], sh[i])
        r, n = lc(s[X], y, L)
        if np.isfinite(r): zs.append(np.arctanh(r)); ws.append(n)
    return float(np.tanh(np.average(zs, weights=ws))) if zs else np.nan
def shifts(): return [int(rng.integers(600, s["n"] - 600)) for s in S]
SH = [shifts() for _ in range(args.nshift)]
CONF = {"before_swap": [i for i, s in enumerate(S) if s["swap"] == 0],
        "after_swap": [i for i, s in enumerate(S) if s["swap"] == 1],
        "all": list(range(len(S)))}
res = {"n_segments": len(S), "recording_h": round(sum(s["n"] for s in S) / 3600, 1),
       "face_h": round(sum(np.isfinite(s["val"]).sum() for s in S) / 3600, 1), "configs": {}}

def test(X, Y, L, sub, nsh=None):
    r = pooled(X, Y, L, sub); null = np.array([pooled(X, Y, L, sub, sh) for sh in SH[:nsh]])
    pos = sum(lc(S[i][X], S[i][Y], L)[0] > 0 for i in sub)
    return {"r": round(r, 4), "p": round(float((np.abs(null) >= abs(r)).mean()), 3), "seg_pos": f"{pos}/{len(sub)}"}
def difftest(X, L, sub, nsh=None):
    dd = pooled(X, "PB2", L, sub) - pooled(X, "SB2", L, sub)
    null = np.array([pooled(X, "PB2", L, sub, sh) - pooled(X, "SB2", L, sub, sh) for sh in SH[:nsh]])
    return {"diff": round(dd, 4), "p": round(float((np.abs(null) >= abs(dd)).mean()), 3)}
def dayboot(X, L, sub):
    days = sorted(set(S[i]["day"] for i in sub)); bs = []
    for _ in range(args.nboot):
        pick = rng.choice(days, len(days)); idx = [i for dd in pick for i in sub if S[i]["day"] == dd]
        zp, zq, ws = [], [], []
        for i in idx:
            rp, n = lc(S[i][X], S[i]["PB2"], L); rq, _ = lc(S[i][X], S[i]["SB2"], L)
            if np.isfinite(rp) and np.isfinite(rq): zp.append(np.arctanh(rp)); zq.append(np.arctanh(rq)); ws.append(n)
        if ws:
            p = np.tanh(np.average(zp, weights=ws)); q = np.tanh(np.average(zq, weights=ws)); bs.append((p, q, p - q))
    bs = np.array(bs)
    return {k: np.percentile(bs[:, j], [2.5, 97.5]).round(3).tolist() for j, k in enumerate(["plant", "sham", "diff"])}

for name, sub in CONF.items():
    o = {"segments": len(sub), "face_h": round(sum(np.isfinite(S[i]["val"]).sum() for i in sub) / 3600, 1),
         "days": sorted(set(S[i]["day"] for i in sub))}
    # heart rate -> B2 (primary; pre-specified lags 0 and 34 s)
    for L in [0, 34]:
        o[f"hr_plantB2@{L}"] = test("hr", "PB2", L, sub, 300); o[f"hr_shamB2@{L}"] = test("hr", "SB2", L, sub, 300)
    o["hr_plant_minus_sham@0"] = difftest("hr", 0, sub, 300)
    o["hr_plant_minus_sham@34"] = difftest("hr", 34, sub, 300)
    o["hr_boot95@34"] = dayboot("hr", 34, sub)
    o["hr_plantB2@0_env_partialled"] = round(pooled("hr_noenv", "PB2_noenv", 0, sub), 4)
    o["hr_shamB2@0_env_partialled"] = round(pooled("hr_noenv", "SB2_noenv", 0, sub), 4)
    amps = [(S[i]["PB2_amp"], S[i]["SB2_amp"]) for i in sub]
    o["B2_envelope_median_mV"] = {"plant": round(float(np.median([a for a, b in amps])), 2), "sham": round(float(np.median([b for a, b in amps])), 2)}
    o["hr_plantB2@0_motion_partialled"] = round(pooled("hr_nomot", "PB2", 0, sub), 4)
    o["hr_boot95@0"] = dayboot("hr", 0, sub)
    # valence -> B2 (pre-specified Δa+Δb = 42 s)
    o["val_plantB2@42"] = test("val", "PB2", 42, sub); o["val_shamB2@42"] = test("val", "SB2", 42, sub)
    o["val_plant_minus_sham@42"] = difftest("val", 42, sub)
    o["val_plantB2@42_motion_partialled"] = round(pooled("val_nomot", "PB2", 42, sub), 4)
    o["val_plantB2@42_env_partialled"] = round(pooled("val_noenv", "PB2_noenv", 42, sub), 4)
    o["val_boot95@42"] = dayboot("val", 42, sub)
    o["path_a_val_hr@8"] = round(pooled("val", "hr", 8, sub), 3)
    res["configs"][name] = o; print(name, json.dumps(o))

# lag curves (pooled, all segments)
lags = list(range(-300, 301, 30))
res["lag_curves"] = {X: {Y: [round(pooled(X, Y, L, CONF["all"]), 4) for L in lags] for Y in ["PB2", "SB2"]} for X in ["hr", "val"]}
res["lags"] = lags

# mediation valence -> M -> B2 with the lag grid searched inside the null
def corr3(s, X, M, Y, da, db, shift=0):
    x, m, y = s[X], s[M], np.roll(s[Y], shift); n = len(x) - da - db
    xs, ms, ys = x[:n], m[da:da + n], y[da + db:da + db + n]
    k = np.isfinite(xs) & np.isfinite(ms) & np.isfinite(ys)
    if k.sum() < 600: return None
    return np.corrcoef(np.vstack([xs[k], ms[k], ys[k]])), int(k.sum())
def ab(M, Y, da, db, sh=None):
    Rs, ws = [], []
    for i, s in enumerate(S):
        o = corr3(s, "val", M, Y, da, db, 0 if sh is None else sh[i])
        if o and np.all(np.isfinite(o[0])): Rs.append(np.arctanh(np.clip(o[0], -.999, .999))); ws.append(o[1])
    R = np.tanh(np.average(Rs, axis=0, weights=ws)); rxm, rxy, rmy = R[0, 1], R[0, 2], R[1, 2]
    b = (rmy - rxy * rxm) / (1 - rxm ** 2); cp = (rxy - rmy * rxm) / (1 - rxm ** 2)
    return rxm, b, rxm * b, rxy, cp
grid = [(0, 0), (8, 34), (8, 52), (10, 30), (30, 10), (35, 40), (20, 20), (40, 40), (60, 60)]
res["mediation"] = {}
for M in ["hr", "co2", "voc"]:
    for Y in ["PB2", "SB2"]:
        vals = {g: ab(M, Y, *g) for g in grid}; best = max(vals, key=lambda g: abs(vals[g][2])); obs = abs(vals[best][2])
        null = [max(abs(ab(M, Y, *g, sh=sh)[2]) for g in grid) for sh in SH[:200]]
        a, b, abv, c, cp = vals[best]
        res["mediation"][f"val->{M}->{Y}"] = {"best_lags": list(best), "a": round(a, 3), "b": round(b, 3), "ab": round(abv, 4),
                                               "c": round(c, 3), "c_prime": round(cp, 3), "p_grid_in_null": round(float(np.mean(np.array(null) >= obs)), 3)}
        print(M, Y, res["mediation"][f"val->{M}->{Y}"])
res["segments"] = [{"seg": s["seg"], "day": s["day"], "swap": s["swap"], "start": s["start"][11:16], "end": s["end"][11:16],
                    "h": round(s["n"] / 3600, 2), "face_h": round(np.isfinite(s["val"]).sum() / 3600, 2),
                    "hr_plant": round(lc(s["hr"], s["PB2"], 0)[0], 3), "hr_sham": round(lc(s["hr"], s["SB2"], 0)[0], 3),
                    "val_plant": round(lc(s["val"], s["PB2"], 42)[0], 3), "val_sham": round(lc(s["val"], s["SB2"], 42)[0], 3),
                    "path_a": round(lc(s["val"], s["hr"], 8)[0], 3)} for s in S]
json.dump(res, open(os.path.join(args.out, "sham_results.json"), "w"), indent=1)
print("wrote", os.path.join(args.out, "sham_results.json"))
