"""Data for the "sample and window" section of the su clustering explainer: data/sample.json.

Recomputes the su_cluster.py sample_v3 filters step by step on catalog_v3.csv (same snr3, same isolation rule) to give
the funnel from all su to the sample, the per-year pool vs. sampled counts, the test-event (anchor) counts, the
distribution of event length above the background (L_dur_noise_s) against the 600 s window end, and the full 12-min
window of the 'Long rumble' example event with every other v3 catalog event inside it.
  ~/miniconda3/envs/surface/bin/python dashboard/cluster_explainer/build_sample.py
"""
import os, sys, json
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "subtype"))
import feasibility as F                                       # noqa: E402

W = "/data/wsd01/ak287/cluster_v3"
MIN_SNR3, ISO_DB, CAP = 18.0, 6.0, 2500                       # as src/cluster/su_cluster.py


def main():
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "tier", "label"])
    c["id"] = "v2_" + c.event_id.astype(str)
    c["t"] = pd.to_datetime(c.onset_utc, utc=True, format="ISO8601")
    a = pd.read_parquet("/data/wsd01/ak287/catalog_v3/amps_v3.parquet", columns=["id", "snr_db"])
    c["snr3"] = c.id.map(a.groupby("id").snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:])))
    c = c.sort_values("t").reset_index(drop=True)
    t = c.t.values.astype("datetime64[s]").astype(np.int64); snr = c.snr3.fillna(0).values
    lo = np.searchsorted(t, t - F.LONG_PRE); hi = np.searchsorted(t, t + F.LONG_POST, side="right")
    ab = c.tier.isin(["A", "B"]).values
    clear = ab & (snr >= MIN_SNR3)
    iso = np.zeros(len(c), bool)
    for i in np.where(clear)[0]:
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        iso[i] = not (len(j) and (snr[j] >= snr[i] - ISO_DB).any())
    su = (c.label == "su").values
    S = pd.read_csv(os.path.join(W, "sample.csv"))
    funnel = [dict(step="All su in catalog v3", n=int(su.sum())),
              dict(step="Tier A or B (label agrees well)", n=int((su & ab).sum())),
              dict(step="3 best stations ≥ 18 dB", n=int((su & clear).sum())),
              dict(step="Alone in its 12-minute window", n=int((su & iso).sum())),
              dict(step="At most 2,500 per year (the sample)", n=int((S.label == "su").sum()))]
    c["year"] = c.t.dt.year
    pool = c[su & iso].groupby("year").size()
    samp = S[S.label == "su"].assign(year=lambda d: d.t0.str[:4].astype(int)).groupby("year").size()
    allsu = c[su].groupby("year").size()
    years = [dict(year=int(y), all=int(allsu.get(y, 0)), pool=int(pool.get(y, 0)), sample=int(samp.get(y, 0))) for y in sorted(allsu.index)]
    anchors = {l: dict(n=int((S.label == l).sum()), pool=int(((c.label == l).values & iso).sum()) if l != "noise" else None) for l in ["eq", "px", "noise"]}

    Fe = pd.read_csv(os.path.join(W, "features.csv")).merge(S[["id", "label"]], on="id")
    d = Fe[Fe.label == "su"].L_dur_noise_s.dropna()
    edges = np.r_[0:200:10, 200:400:20, 400:721:40]
    h, _ = np.histogram(d, bins=edges)
    dur = dict(edges=edges.tolist(), counts=h.tolist(), pct={p: float(np.percentile(d, p)) for p in (50, 90, 99, 99.9)},
               over300=round(float((d > 300).mean()), 4), over500=round(float((d > 500).mean()), 4), n=int(len(d)))

    ex = json.load(open(os.path.join(HERE, "data", "explain.json")))["clusters4"][2]["example"]
    z = np.load(os.path.join(W, "wave_multi", f"{ex['id']}.npz"), allow_pickle=True)
    i = list(z["stations"]).index(ex["station"])
    x, fs = np.asarray(z["data"][i], float), float(z["fs"][i])
    e = F._rms(ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), ss.detrend(x)), fs)
    t0 = pd.Timestamp(ex["t0"]).tz_convert("UTC") if pd.Timestamp(ex["t0"]).tzinfo else pd.Timestamp(ex["t0"], tz="UTC")
    me = c[c.id == ex["id"]].iloc[0]
    nb = c[(c.t >= t0 - pd.Timedelta(F.LONG_PRE, "s")) & (c.t <= t0 + pd.Timedelta(F.LONG_POST, "s")) & (c.id != ex["id"])]
    win = dict(id=ex["id"], station=ex["station"], t0=ex["t0"], snr3=round(float(me.snr3), 1),
               t=(np.arange(len(e)) - F.LONG_PRE).tolist(), env=np.round(e / e.max(), 4).tolist(),
               noise=round(float(np.median(e[:int(F.LONG_PRE - 30)]) / e.max()), 5),
               others=[dict(dt=round((r.t - t0).total_seconds(), 1), snr3=round(float(r.snr3), 1) if np.isfinite(r.snr3) else None, label=r.label, tier=r.tier)
                       for r in nb.itertuples()])
    # the isolation rule on real events: one kept su with weaker neighbours, one rejected su (a neighbour within 6 dB)
    rng = np.random.default_rng(1)
    def neigh(i):
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        return [dict(dt=round(float(t[k] - t[i]), 1), snr3=round(float(snr[k]), 1), label=c.label[k]) for k in j]
    kept = [i for i in np.where(su & iso)[0] if c.id[i] in set(S.id) and 3 <= hi[i] - lo[i] - 1 <= 6]
    rej = [i for i in np.where(su & clear & ~iso)[0] if 2 <= hi[i] - lo[i] - 1 <= 5]
    iso_ex = []
    for name, pool_i in [("kept", kept), ("rejected", rej)]:
        i = int(rng.choice(pool_i))
        iso_ex.append(dict(kind=name, id=c.id[i], t0=str(c.t[i])[:19], snr3=round(float(snr[i]), 1), others=neigh(i)))
    out = dict(iso_ex=iso_ex, funnel=funnel, years=years, anchors=anchors, dur=dur, win=win, cap=CAP, min_snr3=MIN_SNR3, iso_db=ISO_DB,
               pre=F.LONG_PRE, post=F.LONG_POST)
    json.dump(out, open(os.path.join(HERE, "data", "sample.json"), "w"), separators=(",", ":"))
    print(json.dumps(funnel)); print(anchors); print({k: v for k, v in dur.items() if k not in ("edges", "counts")})
    print("example", ex["id"], "snr3", win["snr3"], "others in window", win["others"])


if __name__ == "__main__":
    main()
