"""Data for the su clustering explainer (catalog v3): data/explain.json.

Real numbers only: catalog_v3.csv (locations, M), magnitudes vs ComCat ML, the two k-sweeps of src/cluster/sweep_v3.py
(with / without the pulse features), the su sample's features, a 2-D PCA view of the clustering space (k=2..4 without
pulse features, refitted here with the sweep's settings and checked against labels_k<k>.csv), one example event per
k=4 cluster (nearest to the cluster centre, snr3 >= 30 dB) with its 1-20 Hz envelope and spectrum, the anchors' cluster
shares and the month mix of each cluster.
  ~/miniconda3/envs/surface/bin/python dashboard/cluster_explainer/build.py
"""
import os, json
import numpy as np, pandas as pd
import scipy.signal as ss
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
W = "/data/wsd01/ak287/cluster_v3"
CAT = "/data/wsd01/ak287/catalog_v3/catalog_v3.csv"
NOT_FEATURES = ["id", "best_stations", "L_snr_db", "n_sta_rec", "M_n_sta", "L_n_pulses", "L_pulse_spacing_s"]
SEED, N_DOTS = 0, 2500


def envelope(f, station):
    z = np.load(f, allow_pickle=True)
    st = list(z["stations"])
    i = st.index(station) if station in st else 0
    x, fs = np.asarray(z["data"][i], float), float(z["fs"][i])
    x = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=fs, output="sos"), x - x.mean())
    n = int(fs)                                            # 1-s RMS
    e = np.sqrt(np.convolve(x ** 2, np.ones(2 * n) / (2 * n), "same"))[::n]
    e = e / e.max()
    pk = int(np.argmax(np.abs(x)))
    seg = x[max(0, pk - int(20 * fs)): pk + int(40 * fs)]
    fr, p = ss.welch(seg, fs=fs, nperseg=int(8 * fs))
    fq = np.geomspace(0.5, 25, 50)
    sp = np.interp(fq, fr, p)
    return dict(station=st[i], env=np.round(e, 3).tolist(), freq=np.round(fq, 2).tolist(),
                spec=np.round(10 * np.log10(sp / sp.max()), 1).tolist())


def main():
    out = {}
    C = pd.read_csv(CAT, usecols=["event_id", "tier", "label", "lat", "M", "loc_basis", "onset_utc"])
    out["catalog"] = dict(n=len(C), located={t: round(float(g.lat.notna().mean()), 3) for t, g in C.groupby("tier")},
                          located_all=round(float(C.lat.notna().mean()), 3), n_M=int(C.M.notna().sum()),
                          M_median=round(float(C.M.median()), 2))
    # M vs ComCat ML (as the check in the run log): 2-D counts on a 0.1 grid
    cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False,
                     usecols=["id", "mag", "magType", "type", "t0", "tt", "dist"])
    cc = cc[(cc.type == "earthquake") & cc.magType.str.lower().eq("ml") & (cc.dist <= 40)].drop_duplicates("id").dropna(subset=["t0", "tt"])
    cc["ta"] = pd.to_datetime(cc.t0, utc=True, format="ISO8601") + pd.to_timedelta(cc.tt, "s")
    C["t"] = pd.to_datetime(C.onset_utc, utc=True, format="ISO8601")
    m = pd.merge_asof(C.sort_values("t")[["t", "M"]], cc.sort_values("ta")[["ta", "mag"]], left_on="t", right_on="ta",
                      direction="nearest", tolerance=pd.Timedelta(10, "s")).dropna(subset=["ta", "M"]).drop_duplicates("ta")
    d = m.M - m.mag
    h = m.assign(x=(m.mag / 0.1).round() * 0.1, y=(m.M / 0.1).round() * 0.1).groupby(["x", "y"]).size().reset_index(name="n")
    out["mag"] = dict(n=len(m), bias=round(float(d.median()), 2), std=round(float(d.std()), 2),
                      r=round(float(np.corrcoef(m.M, m.mag)[0, 1]), 2), cells=h.round(1).values.tolist())

    for name, sub in [("pulse", "sweep"), ("nopulse", "sweep_nopulse")]:
        out["sweep_" + name] = pd.read_csv(os.path.join(W, sub, "sweep.csv")).to_dict("records")

    S = pd.read_csv(os.path.join(W, "sample.csv"))
    F = pd.read_csv(os.path.join(W, "features.csv")).merge(S[["id", "label", "snr3", "t0"]], on="id")
    su = F[F.label == "su"].reset_index(drop=True)
    an = F[F.label != "su"].reset_index(drop=True)
    out["pulses"] = su.L_n_pulses.clip(upper=4).value_counts().sort_index().astype(int).to_dict()
    out["pulses"] = {str(int(k)) if k < 4 else "4+": v for k, v in out["pulses"].items()}
    out["n_su"], out["n_anchor"] = len(su), an.label.value_counts().to_dict()

    cols = [c for c in F.columns if c not in NOT_FEATURES + ["label", "snr3", "t0"]]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(su[cols])
    X = np.nan_to_num(qt.transform(su[cols])); XA = np.nan_to_num(qt.transform(an[cols]))
    pca = PCA(2, random_state=SEED).fit(X)
    P, PA = pca.transform(X), pca.transform(XA)
    rng = np.random.default_rng(SEED)
    di = rng.choice(len(X), N_DOTS, replace=False)
    ai = np.concatenate([rng.choice(np.where(an.label == l)[0], 150, replace=False) for l in ["eq", "px", "noise"]])
    dots = dict(x=np.round(P[di, 0], 2).tolist(), y=np.round(P[di, 1], 2).tolist(),
                ax=np.round(PA[ai, 0], 2).tolist(), ay=np.round(PA[ai, 1], 2).tolist(), alabel=an.label.iloc[ai].tolist(),
                var=np.round(pca.explained_variance_ratio_, 3).tolist())
    for k in [2, 3, 4]:
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        ref = pd.read_csv(os.path.join(W, "sweep_nopulse", f"labels_k{k}.csv")).set_index("id").cluster
        print("k", k, "ARI vs sweep labels", round(adjusted_rand_score(ref.loc[su.id], km.labels_), 3))
        g = km.labels_
        # order clusters by spectral centroid (low -> high) so colours mean the same thing at every k
        order = np.argsort([np.median(su.spec_centroid_hz[g == c]) for c in range(k)])
        rank = np.empty(k, int); rank[order] = np.arange(k)
        g = rank[g]; ga = rank[km.predict(XA)]
        dots[f"k{k}"] = g[di].tolist(); dots[f"ak{k}"] = ga[ai].tolist()
        if k == 4:
            su["cluster"], an["cluster"] = g, ga
            cen = np.stack([X[g == c].mean(0) for c in range(k)])
    out["dots"] = dots

    prof = []
    for c in range(4):
        s = su[su.cluster == c]
        dist = np.linalg.norm(X[su.cluster == c] - cen[c], axis=1)
        cand = s.assign(d=dist)
        cand = cand[cand.snr3 >= 30].sort_values("d")
        ex = None
        for _, r in cand.head(10).iterrows():
            f = os.path.join(W, "wave_multi", f"{r.id}.npz")
            if os.path.exists(f):
                ex = dict(id=r.id, t0=r.t0, snr3=round(float(r.snr3), 1), **envelope(f, str(r.best_stations).split(",")[0]))
                break
        mon = pd.to_datetime(s.t0, utc=True, format="ISO8601").dt.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0)
        prof.append(dict(cluster=c, n=len(s), share=round(len(s) / len(su), 3),
                         centroid_hz=round(float(s.spec_centroid_hz.median()), 2), peak_hz=round(float(s.peak_freq_hz.median()), 2),
                         dur10_s=float(s.L_dur10_s.median()), decay_s=float(s.L_decay_s.median()), rise_s=float(s.L_rise_s.median()),
                         similarity=round(float(s.M_env_similarity.median()), 2), snr3=round(float(s.snr3.median()), 1),
                         anchors={l: int((an[an.label == l].cluster == c).sum()) for l in ["eq", "px", "noise"]},
                         month=np.round(mon.to_numpy(), 3).tolist(), example=ex))
    out["clusters4"] = prof
    out["anchor_totals"] = {l: int((an.label == l).sum()) for l in ["eq", "px", "noise"]}
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "data", "explain.json"), "w"), separators=(",", ":"))
    print("wrote", os.path.getsize(os.path.join(HERE, "data", "explain.json")) // 1024, "KB")
    for p in prof:
        print({k: v for k, v in p.items() if k not in ("month", "example")}, p["example"]["id"] if p["example"] else None)


if __name__ == "__main__":
    main()
