"""Which deep-learning picker separates falls, avalanches and quakes best? (9 Dec 2026)

Until now the onset-P feature came from PhaseNet only (pmax_check: 5 PhaseNet weights, fall-vs-avalanche AUC 0.71-0.79,
'instance' kept). Never tried: PhaseNet 'volpick' (volcano-trained), EQTransformer, GPD. Here all of them run on the same
three-component records (full_net/wave3c, window t0 - 60 ... t0 + 240 s, ZNE resampled to 100 Hz) and the same station
times as pn_wide (first arrival t_first and envelope peak t_peak, SNR >= 15 dB):
  p_first  highest P probability within t_first - 3 ... t_first + 5 s
  p_wide   highest P probability within t_first - 3 ... t_peak + 2 s; its time is tP
  s_wide   highest S probability within t_first - 3 ... t_peak + 30 s
  s_max    highest S probability within tP + 0.5 ... t_peak + 30 s;  sp_s = its time - tP
  ps       min(p_wide, s_max): an earthquake-like P and S pair
  det      EQTransformer detection probability within t_first - 3 ... t_peak + 2 s (EQT only)
Event value = median over stations; robustness design 2 = the highest-SNR station only.
Classes: fall (rockfall, ice fall), avalanche (snow avalanche), quake (icequake, summit LF).
Event sets: Rainier refs (env_store, main); external = ESEC Cascades + ESEC Alps (fall, avalanche) and Wes Oct-Nov 2026
labels (av = avalanche, eq/lf/iq/lp = quake). Rock-ice avalanches, debris flows, Nisqually 2011 and Wes heard su (infrasound Yes) are
reported as extra groups (medians only).
Tests: per picker x feature, AUC for each class pair with bootstrap CI (Rainier refs; external sets);
3-class: multinomial logistic (balanced, standardised) on [log10 rise] vs [log10 rise + picker features], 5-fold x 20
repeats on Rainier refs -> balanced accuracy; and fit on Rainier refs, test on external events (transfer).
  ~/miniconda3/envs/surface/bin/python src/source/picker_compare.py measure|analyse
Out: W/audit/pickers/{stations.parquet, events.parquet, result.json}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; I3 = f"{W}/full_net/wave3c"; O = f"{W}/audit/pickers"; PRE = 60.0
MODELS = [("PhaseNet", w) for w in ("instance", "volpick", "stead", "original")] + \
         [("EQTransformer", w) for w in ("original", "pnw", "volpick", "instance")] + [("GPD", w) for w in ("original", "scedc", "instance")]
FEATS = ["p_first", "p_wide", "s_wide", "s_max", "sp_s", "ps", "det"]
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche",
       "Nisqually 2011": "rock-ice aval", "debris flow": "debris flow"}
WES = {"av": "avalanche", "eq": "quake", "lf": "quake", "iq": "quake", "lp": "quake", "su": "su"}
ESEC = {"fall": "fall", "avalanche": "avalanche", "rock-ice avalanche": "rock-ice aval", "ice avalanche": "rock-ice aval"}
CLS = ["fall", "avalanche", "quake"]


def labels():
    E = pd.read_csv(f"{W}/env_store/events.csv"); E = E[E.group.isin(REF)]
    G = [pd.DataFrame(dict(id=E.id, c=E.group.map(REF), src="Rainier refs"))]
    for f, s in (("esec_world", "ESEC Cascades"), ("esec_alps", "ESEC Alps")):
        e = pd.read_csv(f"{W}/audit/{f}/events.csv"); G.append(pd.DataFrame(dict(id=e.id, c=e.cls.map(ESEC), src=s)))
    w = pd.read_csv(f"{W}/audit/wes_blind/events.csv"); w = w[w.label.isin(WES)]
    c = w.label.map(WES).where(~((w.label == "su") & (w.infra.astype(str).str.lower().str.startswith("y"))), "heard su")
    G.append(pd.DataFrame(dict(id=w.id, c=c, src="Wes Oct-Nov 2026")))
    return pd.concat(G).dropna(subset=["c"]).query("c != 'su'").drop_duplicates("id")      # plain Wes su: not a class, skipped (time)


def stations(ids):
    S = pd.concat([pd.read_parquet(f"{W}/audit/{d}/pn_wide_stations.parquet") for d in ("su3d", "wes_blind", "esec_world", "esec_alps")])
    return S[S.id.isin(ids)].drop_duplicates(["id", "sta"]).reset_index(drop=True)


def _stream(s):
    import obspy
    st = obspy.Stream([obspy.Trace(s["data"][k].astype(np.float32), header=dict(sampling_rate=s["fs"], channel=f"HH{c}", station="X", network="XX"))
                       for k, c in zip([0, 2, 1], "ZNE")])
    for tr in st:
        tr.detrend("demean")
    if s["fs"] != 100.0:
        st.resample(100.0)
    return st


def _feat(ann, t0, tf, tp):
    g = {}
    for a in ann:
        k = a.stats.channel.split("_")[-1]
        g[k] = (a.times() + (a.stats.starttime - t0) - PRE, a.data)
    out = dict.fromkeys(FEATS, np.nan)
    if "P" not in g or "S" not in g:
        return out
    (tP, P), (tS, S) = g["P"], g["S"]
    a = (tP >= tf - 3) & (tP <= tf + 5); b = (tP >= tf - 3) & (tP <= tp + 2)
    if not b.any():
        return out
    out["p_first"] = float(P[a].max()) if a.any() else np.nan
    i = np.argmax(np.where(b, P, -1)); out["p_wide"] = float(P[i]); tpk = tP[i]
    sw = (tS >= tf - 3) & (tS <= tp + 30); out["s_wide"] = float(S[sw].max()) if sw.any() else np.nan
    ms = (tS >= tpk + 0.5) & (tS <= tp + 30)
    if ms.any():
        j = np.argmax(np.where(ms, S, -1)); out["s_max"] = float(S[j]); out["sp_s"] = float(tS[j] - tpk); out["ps"] = min(out["p_wide"], out["s_max"])
    if "Detection" in g:
        tD, D = g["Detection"]; d = (tD >= tf - 3) & (tD <= tp + 2); out["det"] = float(D[d].max()) if d.any() else np.nan
    return out


def measure():
    import torch, seisbench.models as sbm
    os.makedirs(O, exist_ok=True)
    L = labels(); S = stations(set(L.id)); dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = {f"{a}:{w}": getattr(sbm, a).from_pretrained(w).to(dev).eval() for a, w in MODELS}
    print(len(L), "events", len(S), "stations", dev, flush=True)
    rows = []
    for k, (eid, d) in enumerate(S.groupby("id")):
        p = f"{I3}/{eid}.npz"
        if not os.path.exists(p):
            continue
        sites = np.load(p, allow_pickle=True)["sites"][0]
        for r in d.itertuples():
            if r.sta not in sites:
                continue
            st = _stream(sites[r.sta]); t0 = st[0].stats.starttime
            for name, m in M.items():
                try:
                    with torch.no_grad():
                        v = _feat(m.annotate(st), t0, r.t_first, r.t_peak)
                except Exception as e:
                    v = dict.fromkeys(FEATS, np.nan); print("fail", eid, r.sta, name, str(e)[:80], flush=True)
                rows.append(dict(id=eid, sta=r.sta, snr_db=r.snr_db, t_first=r.t_first, t_peak=r.t_peak, model=name, **v))
        if k % 100 == 0:
            print(k, "events done", flush=True)
    pd.DataFrame(rows).merge(L, on="id").to_parquet(f"{O}/stations.parquet", index=False); print("MEASURE_DONE", flush=True)


def _auc(a, b, nb=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    rng = np.random.default_rng(seed); y = np.r_[np.ones(len(a)), np.zeros(len(b))]; v = float(roc_auc_score(y, np.r_[a, b]))
    bs = [roc_auc_score(y, np.r_[a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]]) for _ in range(nb)]
    return [round(v, 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), len(a), len(b)]


def _clf():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def _bacc_cv(X, y, reps=20):
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    acc, cm = [], np.zeros((3, 3))
    for r in range(reps):
        pr = np.empty(len(y), object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            pr[te] = _clf().fit(X[tr], y[tr]).predict(X[te])
        acc.append(balanced_accuracy_score(y, pr)); cm += confusion_matrix(y, pr, labels=CLS)
    return dict(bacc=round(float(np.mean(acc)), 3), bacc_sd=round(float(np.std(acc)), 3),
                recall={c: round(float(cm[i, i] / cm[i].sum()), 3) for i, c in enumerate(CLS)})


def analyse():
    from sklearn.metrics import balanced_accuracy_score
    D = pd.read_parquet(f"{O}/stations.parquet"); D["rise"] = (D.t_peak - D.t_first).clip(lower=0.5)
    med = D.groupby(["id", "c", "src", "model"])[FEATS + ["rise", "snr_db"]].median()
    best = D.loc[D.groupby(["id", "model"]).snr_db.idxmax()].set_index(["id", "c", "src", "model"])[FEATS + ["rise", "snr_db"]]
    med.reset_index().to_parquet(f"{O}/events.parquet", index=False)
    res = dict(n=med.xs(MODELS[0][0] + ":" + MODELS[0][1], level="model").reset_index().groupby(["src", "c"]).size().unstack(fill_value=0).to_dict(orient="index"))
    pairs = [("fall", "avalanche"), ("quake", "avalanche"), ("quake", "fall")]          # first class expected higher P
    for design, V in (("median", med), ("best_station", best)):
        V = V.reset_index(); out = {}
        for m, d in V.groupby("model"):
            o = {"medians": {s: d[d.src == s].groupby("c")[FEATS].median().round(3).dropna(how="all", axis=1).to_dict(orient="index") for s in d.src.unique()}}
            for setname, q in (("rainier", d.src == "Rainier refs"), ("external", d.src != "Rainier refs")):
                x = d[q]
                o[setname] = {f: {f"{a}>{b}": _auc(x[x.c == a][f], x[x.c == b][f]) for a, b in pairs} for f in FEATS if x[f].notna().any()}
            out[m] = o
        res[f"auc_{design}"] = out
        print(design, "AUC done", flush=True)

    # 3-class: rise alone vs rise + picker features (Rainier CV; Rainier -> external transfer)
    V = med.reset_index(); V["lrise"] = np.log10(V.rise)
    R0 = V[(V.src == "Rainier refs") & V.c.isin(CLS)]; X0 = V[(V.src != "Rainier refs") & V.c.isin(CLS)]
    base = R0[R0.model == "PhaseNet:instance"]; xb = X0[X0.model == "PhaseNet:instance"]
    three = {"rise_only": dict(cv=_bacc_cv(base[["lrise"]].values, base.c.values),
                               transfer=round(float(balanced_accuracy_score(xb.c, _clf().fit(base[["lrise"]].values, base.c).predict(xb[["lrise"]].values))), 3))}
    for m in R0.model.unique():
        r, x = R0[R0.model == m], X0[X0.model == m]
        for nm, cols in (("P", ["p_wide"]), ("P+S", ["p_wide", "s_wide", "ps"])):
            f = ["lrise"] + cols + (["det"] if m.startswith("EQT") and nm == "P+S" else [])
            three[f"{m}|{nm}"] = dict(cv=_bacc_cv(r[f].values, r.c.values),
                                      transfer=round(float(balanced_accuracy_score(x.c, _clf().fit(r[f].values, r.c).predict(x[f].values))), 3))
        print("3-class", m, three[f"{m}|P+S"], flush=True)
    res["three_class"] = three
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("PICKERS_DONE", flush=True)


if __name__ == "__main__":
    {"measure": measure, "analyse": analyse}[sys.argv[1]]()
