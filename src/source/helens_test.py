"""Transfer test of the fall-vs-avalanche features to Mount St Helens ESEC events (8 Dec 2026).

The Rainier-corrected features (station terms, distance slopes) do not exist at Helens, so the same raw features are
measured the same way on both volcanoes from the 3-component records (full_net/wave3c, t0 - 60 ... + 240 s):
  p_max_instance, p_max_stead   PhaseNet P probability at the onset (pn3c.one)
  rise_s    onset (pn3c._onset) to the peak of the 1-s, 1-16 Hz vertical envelope
  dur_s     time between the first and last sample of that envelope above max(1/4 peak, 2 x noise)
Event value = median over stations with SNR >= 15 dB.
  helens    no training: medians and AUC (rock fall vs snow avalanche), Helens ESEC only
  transfer  logistic (balanced) on Rainier ESEC + NPS + flow-log rock / ice falls vs snow avalanches (3-comp SNR >= 35 dB),
            features p_max (2 weights) + log rise + log dur; applied unchanged to Helens; AUC and calls at 0.3 / 0.7
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/helens_test.py
Out: W/audit/helens/{features.csv, result.json}
"""
import os, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import pn3c
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/helens"; I3 = f"{W}/full_net/wave3c"


def raw(eid):
    from scipy.signal import butter, sosfiltfilt, hilbert
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return []
    sites = np.load(p, allow_pickle=True)["sites"][0]; out = []
    for sta, s in sites.items():
        z = s["data"][0].astype(float); fs = s["fs"]; o = pn3c._onset(z, fs)
        if o is None:
            continue
        y = sosfiltfilt(butter(4, [1.0, min(16.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), z - z.mean())
        e = np.convolve(np.abs(hilbert(y)), np.ones(int(fs)) / int(fs), "same"); t = np.arange(len(y)) / fs - pn3c.PRE
        nz = (t >= -55) & (t < -10); noise = float(np.median(e[nz])); sr = (t >= -30) & (t <= 230)
        ip = int(np.argmax(np.where(sr, e, -np.inf))); lev = max(0.25 * e[ip], 2 * noise)
        above = np.where((e > lev) & sr)[0]
        if len(above) < 2:                                     # 1-16 Hz peak not above 2 x noise: skip the station
            continue
        out.append(dict(id=eid, sta=sta, d_km=s["d_km"], snr_db=o[1], rise_s=float(max(t[ip] - o[0], 0.1)), dur_s=float((above[-1] - above[0]) / fs)))
    return out


def feats(ids):
    with Pool(16) as p:
        R = pd.DataFrame([x for y in p.map(raw, ids, chunksize=2) for x in y])
        P = pd.DataFrame([x for y in p.map(pn3c.one, ids, chunksize=2) for x in y])
    R = R.groupby("id")[["rise_s", "dur_s", "snr_db", "d_km"]].median().reset_index()
    P = P.groupby("id")[["p_max_instance", "p_max_stead", "s_max_instance"]].median().reset_index()
    return R.merge(P, on="id", how="outer")


def main():
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    os.makedirs(O, exist_ok=True)
    H = pd.read_csv(f"{W}/audit/helens_events.csv"); E = pd.read_csv(f"{W}/env_store/events.csv")
    Rr = E[E.group.isin(["rockfall", "ice fall", "snow avalanche"])]
    F = feats(list(H.id) + list(Rr.id))
    Hf = H.merge(F, on="id"); Rf = Rr[["id", "group", "source", "t0"]].merge(F, on="id")
    Hf["volcano"] = "Helens"; Rf["volcano"] = "Rainier"
    pd.concat([Hf, Rf]).to_csv(f"{O}/features.csv", index=False)
    cols = ["p_max_instance", "p_max_stead", "rise_s", "dur_s", "s_max_instance"]
    res = dict(n_helens=Hf.group.value_counts().to_dict(),
               medians_helens=Hf.groupby("group")[cols + ["snr_db", "d_km"]].median().round(3).to_dict(orient="index"),
               medians_rainier=Rf.assign(g=Rf.group.replace({"ice fall": "rockfall"})).groupby("g")[cols + ["snr_db"]].median().round(3).to_dict(orient="index"))
    hf = Hf[Hf.group.isin(["rockfall", "snow avalanche"])]; y = (hf.group == "snow avalanche").astype(int).values
    res["helens_auc_aval_higher"] = {c: round(float(roc_auc_score(y, hf[c])), 3) for c in cols if hf[c].notna().all()}
    X = lambda D: np.column_stack([D.p_max_instance, D.p_max_stead, np.log10(D.rise_s), np.log10(D.dur_s)])
    tr = Rf[Rf.snr_db >= 35].dropna(subset=cols[:4]); ytr = (tr.group == "snow avalanche").astype(int).values
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)).fit(X(tr), ytr)
    te = Hf.dropna(subset=cols[:4]).copy(); te["p_aval"] = m.predict_proba(X(te))[:, 1]
    te["call"] = np.where(te.p_aval >= 0.7, "avalanche-like", np.where(te.p_aval <= 0.3, "fall-like", "?"))
    fa = te[te.group.isin(["rockfall", "snow avalanche"])]
    res["transfer"] = dict(n_train_fall=int((ytr == 0).sum()), n_train_aval=int(ytr.sum()),
                           auc=round(float(roc_auc_score((fa.group == "snow avalanche").astype(int), fa.p_aval)), 3),
                           calls=pd.crosstab(te.group, te.call).to_dict(orient="index"),
                           per_event=te[["id", "group", "t0", "p_max_instance", "rise_s", "dur_s", "snr_db", "p_aval", "call"]].round(3).to_dict(orient="records"))
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("HELENS_DONE", flush=True)


if __name__ == "__main__":
    main()
