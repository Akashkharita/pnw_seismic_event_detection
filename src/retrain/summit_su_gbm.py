"""Cheap root-cause test before any QuakeXNet retrain: does adding the curated summit su (summit_su_build.py) to the
training su fix a physical-feature px/su classifier on the summit, without losing the real blasts?

Same Z features and classifier as px_diag_report.py (HistGradientBoosting, snr_db left out). Classes are weighted
to equal total weight. Models:
  A  train px vs train su                                   (px_diag baseline)
  B  train px vs train su + curated summit su 2010-2019
  C  as B, curated capped at CAP traces per station           (checks that a few summit stations do not drive it)
Evaluated on:
  - training px recall, out-of-fold (5-fold grouped by event), overall and by event-station distance bin
  - training su (all, and Rainier stations) out-of-fold px share
  - curated summit su 2020-2022 (held out by year) px share
  - summit gate detections (px_diag summit_feats.csv, gate weeks: not in the curated set) px share, by the model's
    own call, by SNR bin and day/night
Also a frequency check: Z peak frequency / band ratios of the curated traces in velocity (this) and in counts
(summit_su feats.csv), against training and gate.

    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su_gbm.py  -> /data/wsd01/ak287/summit_su/gbm_report.txt
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from su_features import FEATURE_NAMES

PD, SU = "/data/wsd01/ak287/px_diag", "/data/wsd01/ak287/summit_su"
RAINIER = {"RCM", "RCS", "STAR", "OBSR", "PR04", "PR05", "PARA", "LON", "LO2", "GTWY", "SIFT", "CRBN", "FMW", "RER"}
CAP, TEST_FROM = 600, 2020

t = pd.read_csv(f"{PD}/train_feats.csv")
dist = pd.read_csv(f"{PD}/train_px_dist.csv", usecols=["row", "dist_km"]).set_index("row").dist_km
t["dist_km"] = t.row.map(dist)
t["grp"] = t.event_id
s = pd.read_csv(f"{PD}/summit_feats.csv")
c = pd.read_csv(f"{SU}/curated_feats.csv")
c["year"] = c.onset.str[:4].astype(int)
c["grp"] = c.id
F = [f for f in FEATURE_NAMES if t[f].notna().mean() > 0.8]

L = []
pr = lambda *a: L.append(" ".join(str(x) for x in a))
q = lambda v: f"{v.median():5.2f} [{v.quantile(.25):5.2f},{v.quantile(.75):5.2f}]"

pr("== 0. Frequency check: Z peak frequency (Hz) and band ratios, median [IQR]")
cnt = pd.read_csv(f"{SU}/feats.csv").merge(pd.read_csv(f"{SU}/events.csv", usecols=["id", "group"]), on="id")
cur_c = cnt.merge(c[["id", "station"]], on=["id", "station"])          # the same traces, counts 100 Hz
rows = [("train px (vel 50 Hz)", t[t.cls == "px"]), ("train su (vel 50 Hz)", t[t.cls == "su"]),
        ("train su Rainier", t[(t.cls == "su") & t.station_code.isin(RAINIER)]),
        ("gate summit px (vel)", s[s.cls == "px"]), ("gate summit su (vel)", s[s.cls == "su"]),
        ("curated v3_px (vel)", c[c.group == "v3_px"]), ("curated v3_su (vel)", c[c.group == "v3_su"]),
        ("curated v3_px (counts)", cur_c[cur_c.group == "v3_px"]), ("curated v3_su (counts)", cur_c[cur_c.group == "v3_su"])]
pr(f"{'':24s} {'n':>6s}  {'peak_freq':18s} {'band 1-3':18s} {'band 3-6':18s} {'duration_s':18s}")
for k, x in rows:
    pr(f"{k:24s} {len(x):6d}  {q(x.peak_freq_hz)}  {q(x.band_ratio_1_3)}  {q(x.band_ratio_3_6)}  {q(x.duration_s)}")
pr("curated by station (vel), peak_freq median / n:",
   c.groupby("station").peak_freq_hz.agg(["median", "size"]).sort_values("size", ascending=False).head(8).round(2).to_dict("index"))


def fit_eval(name, extra):
    tr = pd.concat([t[t.cls.isin(["px", "su"])].assign(src="train"), extra.assign(cls="su", src="curated")], ignore_index=True)
    y = (tr.cls == "px").to_numpy().astype(int)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, y, tr.grp):
        m = clf().fit(tr[F].iloc[a], y[a], sample_weight=w[a])
        oof[b] = m.predict_proba(tr[F].iloc[b])[:, 1]
    m = clf().fit(tr[F], y, sample_weight=w)
    tr["p"] = oof
    tp, ts = tr[(tr.src == "train") & (tr.cls == "px")], tr[(tr.src == "train") & (tr.cls == "su")]
    r = {"model": name, "n_curated_train": len(extra),
         "train px recall": (tp.p > .5).mean(), "train su -> px": (ts.p > .5).mean(),
         "train su Rainier -> px": (ts[ts.station_code.isin(RAINIER)].p > .5).mean()}
    for lo, hi in [(0, 25), (25, 50), (50, 80), (80, 150), (150, 1e4)]:
        r[f"px recall {lo}-{hi if hi < 1e4 else ''} km"] = (tp[tp.dist_km.between(lo, hi, inclusive="left")].p > .5).mean()
    ct = c[c.year >= TEST_FROM]
    pc = m.predict_proba(ct[F])[:, 1]
    r["curated 2020-22 -> px"] = (pc > .5).mean()
    for g in ["v3_px", "v3_su"]:
        r[f"curated 2020-22 {g} -> px"] = (pc[(ct.group == g).to_numpy()] > .5).mean()
    ps = m.predict_proba(s[F])[:, 1]
    r["gate summit -> px"] = (ps > .5).mean()
    for g in ["px", "su"]:
        r[f"gate (model said {g}) -> px"] = (ps[(s.cls == g).to_numpy()] > .5).mean()
    night = ((s.local_hour < 6) | (s.local_hour >= 20)).to_numpy()
    r["gate night -> px"], r["gate day -> px"] = (ps[night] > .5).mean(), (ps[~night] > .5).mean()
    snr = pd.cut(s.snr_db, [-np.inf, 10, 15, 20, 30, np.inf])
    for b, v in pd.Series(ps > .5).groupby(snr.to_numpy(), observed=True).mean().items():
        r[f"gate SNR {b} -> px"] = v
    return r


cur_tr = c[c.year < TEST_FROM]
capped = cur_tr.groupby("station", group_keys=False).apply(lambda g: g.sample(min(len(g), CAP), random_state=0))
res = pd.DataFrame([fit_eval("A baseline", cur_tr.iloc[:0]), fit_eval("B + curated", cur_tr),
                    fit_eval(f"C + curated cap {CAP}/sta", capped)]).set_index("model").T
pr("\n== 1. GBM px share (p > 0.5); want: px recall stays high, every summit row goes down")
pr(res.to_string(float_format=lambda v: f"{v:.3f}" if abs(v) < 2 else f"{v:.0f}"))
open(f"{SU}/gbm_report.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
