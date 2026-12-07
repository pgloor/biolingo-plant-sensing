#!/usr/bin/env python3
"""
sham_drift_check.py — round-2 checks for Section 3.8 (sensors-4677705).

Run after sham_replication.py in the same interpreter (it uses S, segs, sos_b2, pooled, CONF, ab):
    exec(open("analysis/sham_replication.py").read()); exec(open("analysis/sham_drift_check.py").read())

Reports (1) recording days and face-present hours before/after the cable swap, (2) the heart-rate correlation of the
plant and sham B2 envelopes under 10-, 30- and 60-min running-median and linear detrending, (3) within-segment slopes
of the raw envelopes and of heart rate (drift check for the sham's negative correlation), (4) the mediation values
at the pre-specified lags (8 s, 34 s) beside the grid optimum.
"""
import numpy as np, pandas as pd
from scipy.signal import hilbert, sosfiltfilt
rows = [{"day": s["day"], "after_swap": s["swap"], "hours": s["n"] / 3600, "face_h": np.isfinite(s["val"]).sum() / 3600} for s in S]
dt = pd.DataFrame(rows).groupby(["day", "after_swap"]).agg(segments=("hours", "size"), hours=("hours", "sum"), face_h=("face_h", "sum")).round(1)
print(dt); print(dt.groupby(level="after_swap").sum().round(1))
def env_detr(x, w):
    e = np.abs(hilbert(sosfiltfilt(sos_b2, x - x.mean())))
    if w == "linear":
        t = np.arange(len(e)); return e - np.polyval(np.polyfit(t, e, 1), t)
    return e - pd.Series(e).rolling(w, center=True, min_periods=w // 6).median().values
sub, subA = CONF["all"], CONF["before_swap"]
for w, lab in [(600, "10 min"), (1800, "30 min (used)"), (3600, "60 min"), ("linear", "linear")]:
    for s in S:
        for ch, n in [("plant", "P"), ("sham", "S")]:
            s[n + "B2w"] = env_detr(segs[s["seg"]][ch].interpolate().bfill().ffill().values, w)
    print(f"detrend {lab:14s} lag0 all: plant {pooled('hr','PB2w',0,sub):+.3f} sham {pooled('hr','SB2w',0,sub):+.3f} | unit A: plant {pooled('hr','PB2w',0,subA):+.3f} sham {pooled('hr','SB2w',0,subA):+.3f}")
sl = []
for s in S:
    g = segs[s["seg"]]; t = np.arange(len(g)) / 3600
    es = np.abs(hilbert(sosfiltfilt(sos_b2, (x := g["sham"].interpolate().bfill().ffill().values) - x.mean())))
    ep = np.abs(hilbert(sosfiltfilt(sos_b2, (y := g["plant"].interpolate().bfill().ffill().values) - y.mean())))
    hr = g["hr_bpm"].interpolate(limit=60).values; m = np.isfinite(hr)
    sl.append({"seg": s["seg"], "swap": s["swap"], "sham_env_slope": np.polyfit(t, es, 1)[0], "plant_env_slope": np.polyfit(t, ep, 1)[0], "hr_slope": np.polyfit(t[m], hr[m], 1)[0]})
sl = pd.DataFrame(sl); print(sl.round(3).to_string())
print("corr(sham envelope slope, HR slope) across segments:", round(np.corrcoef(sl.sham_env_slope, sl.hr_slope)[0, 1], 3))
for Y in ["PB2", "SB2"]:
    for g_ in [(8, 34), (0, 0), (8, 52)]:
        a, b, abv, c, cp = ab("hr", Y, *g_); print(f"val->hr->{Y} lags {g_}: a={a:+.3f} b={b:+.3f} ab={abv:+.4f} c={c:+.3f} c'={cp:+.3f}")
