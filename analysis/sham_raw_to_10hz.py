# plant_sham_raw_YYYYMMDD.jsonl -> raw10hz/YYYYMMDD.npz : 10 Hz bin means per unit
# 'plant' in the raw file = SGP40 unit, 'sham' = SCD41 unit (fixed labels, independent of the swap)
import json, sys, numpy as np, datetime as dt
src, dst = sys.argv[1], sys.argv[2]
B = {"plant": [], "sham": []}
with open(src) as f:
    for line in f:
        try: j = json.loads(line)
        except Exception: continue
        v = j.get("v") or []
        if len(v) < 10: continue                       # skip 1-sample reconnect batches
        t = dt.datetime.fromisoformat(j["ts"]).timestamp()
        B[j["ch"]].append((t, j.get("unit_ms") or 0, np.asarray(v, np.float32), j.get("gas_ms_ago")))
out = {}
for ch, rows in B.items():
    if len(rows) < 100: continue
    rows.sort(key=lambda r: r[0])
    du = np.diff([r[1] for r in rows]); n = np.array([len(r[2]) for r in rows])
    ok = (du > 100) & (du < 2000)
    rate = float(np.median(n[1:][ok] / (du[ok] / 1000.0)))       # effective samples/s
    t0 = int(rows[0][0] // 1) ; t1 = int(rows[-1][0] // 1) + 1
    nb = (t1 - t0) * 10
    s = np.zeros(nb, np.float64); c = np.zeros(nb, np.int32)
    gas = np.full(nb, np.nan, np.float32)
    for t, _, v, g in rows:
        ts = t - (len(v) - 1 - np.arange(len(v))) / rate        # last sample at the batch timestamp
        k = ((ts - t0) * 10).astype(np.int64); m = (k >= 0) & (k < nb)
        np.add.at(s, k[m], v[m]); np.add.at(c, k[m], 1)
        kb = int((t - t0) * 10)
        if g is not None and 0 <= kb < nb: gas[kb] = g
    mean = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)
    out[ch + "_mv"] = mean; out[ch + "_n"] = c.astype(np.int16); out[ch + "_gasms"] = gas
    out[ch + "_t0"] = np.array(t0); out[ch + "_rate"] = np.array(rate)
    print(ch, "rate %.1f Hz" % rate, "bins", nb, "filled %.2f" % (c > 0).mean())
np.savez_compressed(dst, **out)
