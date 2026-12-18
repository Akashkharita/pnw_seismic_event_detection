"""Rockfall vs snow avalanche on a cleaned reference set with three by-eye features (4 Dec 2026).

The reference gallery (dashboard/book/figures/ref_gallery) showed: clean rock falls are short (10-35 s), rise fast and
carry energy up to 20-40 Hz that dies first; clean avalanches are long (40-100+ s), build slowly and stay below ~8 Hz.
It also showed bad references:
  NOISE     windows with no event in them (noise / glitches only) -> dropped
  Nisqually the 10 ESEC 'Nisqually 1-10' events of June-July 2011 ('rock fall, rock and ice avalanche') -> own group,
            scored by the rock/avalanche model but not used to fit it
  unsure    notes with '?' / 'probable' -> kept in 'clean', dropped in 'strict'
Features, at the nearest station with data (the gallery station), on the raw counts:
  dur_s     seconds the 1-20 Hz 2-s RMS envelope stays above max(1/4 of its peak, 2x noise)
  rise_s    peak time minus the start (first sample > 2x noise going back from the peak)
  hf_db     energy 10-30 Hz over 1-10 Hz from the start to the end of the event, dB
Noise: median envelope over -115..-30 s of the labelled time; peak searched in -30..+200 s.
Test: single-feature AUC (direction-free) and a 3-feature logistic (balanced) held out by episode (class | day), 95%
bootstrap over episodes; nearest-station distance alone as a confound check.
  ~/miniconda3/envs/surface/bin/python src/source/rock_aval_clean.py
Out: /data/wsd01/ak287/source/epoch/rock_aval_clean/{features.csv,result.json}
"""
import os, re, json
import numpy as np, pandas as pd
import scipy.signal as ss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

E = "/data/wsd01/ak287/source/epoch"
O = os.path.join(E, "rock_aval_clean")
PRE, NB, SEED = 120.0, 1000, 0
NOISE = {"logR121", "logR122", "logR123", "mora42a", "logR112"}     # gallery 4 Dec: no event in the window
FEATS = ["dur_s", "rise_s", "hf_db"]
UNSURE = re.compile(r"\?|probabl|prob\b", re.I)


def rms(x, fs, w=2.0):
    n = int(w * fs); c = np.cumsum(np.r_[0, x ** 2]); i = np.arange(0, len(x) - n, int(fs))
    return np.sqrt((c[i + n] - c[i]) / n)


def measure(r):
    z = np.load(f"{r.wdir}/{r.id}.npz", allow_pickle=True)
    names = [str(s) for s in z["stations"]]; n = len(z["data"])
    i = names.index(r.near_sta) if isinstance(r.near_sta, str) and r.near_sta in names else int(np.argmin(z["dist"][:n]))
    fs = float(z["fs"][i]); x = ss.detrend(np.asarray(z["data"][i], float))
    bp = lambda lo, hi: ss.sosfiltfilt(ss.butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x)
    e = rms(bp(1, 20), fs); t = np.arange(len(e)) - PRE
    nz = np.median(e[(t >= -115) & (t < -30)]); sr = (t >= -30) & (t <= 200)
    ip = int(np.flatnonzero(sr)[np.argmax(e[sr])]); thr = max(0.25 * e[ip], 2 * nz)
    a = ip
    while a > 0 and e[a - 1] > 2 * nz:
        a -= 1
    b = ip
    while b < len(e) - 1 and e[b + 1] > 2 * nz:
        b += 1
    lo_, hi_ = bp(1, 10), bp(10, 30); k0, k1 = int((a) * fs), int((b + 2) * fs)
    hf = 10 * np.log10(np.sum(hi_[k0:k1] ** 2) / np.sum(lo_[k0:k1] ** 2))
    return dict(id=r.id, sta=names[i], d_km=float(z["dist"][i]), snr_db=float(20 * np.log10(e[ip] / nz)),
                dur_s=float((e[a:b + 1] >= thr).sum()), rise_s=float(ip - a), hf_db=float(hf))


def boot(y, s, g, rng):
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}; out = []
    for _ in range(NB):
        j = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(np.unique(y[j])) == 2:
            out.append(roc_auc_score(y[j], s[j]))
    return [round(float(np.percentile(out, q)), 3) for q in (2.5, 97.5)]


def main():
    os.makedirs(O, exist_ok=True)
    U = pd.read_csv(f"{E}/refs_used.csv"); U = U[U.cls.isin(["rockfall", "snow avalanche"])]
    F = pd.read_parquet(f"{E}/ref_features.parquet", columns=["id", "near_sta"])
    N = pd.concat([pd.read_csv("/data/wsd01/ak287/subtype/refs.csv", usecols=["id", "note"]),
                   pd.read_csv("/data/wsd01/ak287/subtype/mora/windows_v2.csv", usecols=["id", "note"])]).drop_duplicates("id")
    U = U.merge(F, on="id", how="left").merge(N, on="id", how="left")
    M = pd.DataFrame([measure(r) for r in U.itertuples()])
    U = U.merge(M, on="id")
    U["group"] = np.where(U.id.isin(NOISE), "noise", np.where(U.note.fillna("").str.contains("Nisqually"), "Nisqually 2011", U.cls))
    U["unsure"] = U.note.fillna("").str.contains(UNSURE)
    U["episode"] = U.cls + "|" + pd.to_datetime(U.t0, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    U.to_csv(os.path.join(O, "features.csv"), index=False)
    print(U.groupby("group")[FEATS + ["d_km", "snr_db"]].median().round(1).to_string(), flush=True)
    res = {}; rng = np.random.default_rng(SEED)
    for name, keep in [("clean", ~U.group.isin(["noise", "Nisqually 2011"])), ("strict", ~U.group.isin(["noise", "Nisqually 2011"]) & ~U.unsure)]:
        D = U[keep].reset_index(drop=True); y = (D.cls == "snow avalanche").astype(int).values; g = D.episode.values
        X = D[FEATS].values; r = dict(n_rock=int((y == 0).sum()), n_aval=int((y == 1).sum()), single={})
        for f in FEATS + ["d_km", "snr_db"]:
            u = roc_auc_score(y, D[f]); r["single"][f] = dict(auc=round(float(max(u, 1 - u)), 3), aval_higher=bool(u > 0.5),
                                                                ci=boot(y, D[f].values * (1 if u > 0.5 else -1), g, rng))
        s = np.full(len(D), np.nan)
        for k in np.unique(g):
            m = g == k
            mdl = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X[~m], y[~m])
            s[m] = mdl.predict_proba(X[m])[:, 1]
        r["model3"] = dict(auc=round(float(roc_auc_score(y, s)), 3), ci=boot(y, s, g, rng))
        mdl = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
        r["coef"] = dict(zip(FEATS, np.round(mdl[-1].coef_[0], 2).tolist()))
        Nq = U[U.group == "Nisqually 2011"]; r["nisqually_p_aval"] = round(float(np.median(mdl.predict_proba(Nq[FEATS].values)[:, 1])), 2)
        res[name] = r
        print(name, json.dumps(r), flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("RA_DONE")


if __name__ == "__main__":
    main()
