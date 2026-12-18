"""Rebuild the rockfall and ice-fall references (ledger C77 follow-up).

C77: the frozen model typed 0 of 9 new NPS rockfalls / ice falls correctly although cross-validation said 0.75-0.81.
Suspected cause: the CV split events at random, and the rockfall / ice-fall references are a few episodes (10 Nisqually
rockfalls in June-July 2011, 10 flow-log rockfalls in summer 2022, 3 Nisqually ice falls in Sep 2021), so neighbours
from the same episode sat on both sides of the split.

  cv   : per-class recall with random 5-fold vs episode-held-out folds (episode = same volcano, gap < EPISODE_D days)
  build: references v2 = old references minus uncertain flow-log labels ("?") + timed NPS events (mora_check.py),
         then the same episode-held-out CV, with the recall on the NPS events reported separately
  ~/miniconda3/envs/surface/bin/python src/subtype/rebuild_refs.py cv|build
Out: data/subtype/rebuild_refs.txt, W/refs_v2.csv, W/features_v2.csv
"""
import os, sys, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F

EPISODE_D = 14
N_REP = 5
COLS = F.LONG_FEATURES + F.MULTI_FEATURES
OUT = os.path.join(F.REPO, "data", "subtype", "rebuild_refs.txt")
# NPS events left out: heard but "nothing obvious on seismic" (136, 137); 2012 email of uncertain class (42b)
NPS_DROP = {"mora136", "mora137", "mora42b"}


def load_old():
    T = pd.read_csv(os.path.join(F.W, "features_long.csv")).merge(pd.read_csv(os.path.join(F.W, "features_multi.csv")), on="id")
    R = pd.read_csv(os.path.join(F.W, "refs.csv"))
    return T.merge(R[["id", "cls", "volcano", "t0", "source", "note"]], on="id")


def load_nps():
    X = pd.read_csv(os.path.join(F.W, "mora", "features.csv")).merge(pd.read_csv(os.path.join(F.W, "mora", "windows.csv")), on="id")
    X = X[~X.id.isin(NPS_DROP)].copy()
    X["source"] = "NPS"
    return X


def episodes(D):
    """Group id: events at one volcano closer than EPISODE_D days in time chain into one episode (any class)."""
    D = D.copy()
    D["t"] = pd.to_datetime(D.t0, utc=True, format="ISO8601")
    g = np.empty(len(D), object)
    for v, s in D.sort_values("t").groupby("volcano"):
        new = s.t.diff().dt.total_seconds().fillna(1e12) > EPISODE_D * 86400
        g[D.index.get_indexer(s.index)] = v + "_" + new.cumsum().astype(str)
    return g


def recall(D, grouped, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    y = D.cls.to_numpy()
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed) if grouped else StratifiedKFold(5, shuffle=True, random_state=seed)
    pred = np.empty(len(D), object)
    for tr, te in cv.split(D, y, D.episode if grouped else None):
        med = D.iloc[tr][COLS].median()
        m = RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=16)
        m.fit(D.iloc[tr][COLS].fillna(med), y[tr])
        pred[te] = m.predict(D.iloc[te][COLS].fillna(med))
    return pred


def table(D, label):
    out, P = [], {}
    for grouped in (False, True):
        preds = [recall(D, grouped, s) for s in range(N_REP)]
        P[grouped] = preds
        acc = pd.DataFrame({s: pd.Series(p == D.cls.to_numpy()).groupby(D.cls.to_numpy()).mean() for s, p in enumerate(preds)})
        out.append(acc.mean(1).rename("episode held out" if grouped else "random split"))
    t = pd.concat(out, axis=1).round(2)
    t["n"] = D.cls.value_counts()
    t["episodes"] = D.groupby("cls").episode.nunique()
    return f"{label}: recall per class (mean of {N_REP} seeds)\n{t.to_string()}\n" \
           f"balanced accuracy: random {t['random split'].mean():.2f}, episode held out {t['episode held out'].mean():.2f}\n", P


def cv():
    D = load_old()
    D["episode"] = episodes(D)
    s, _ = table(D, "old references")
    big = D[D.cls.isin(["rockfall", "ice fall"])].groupby(["cls", "episode"]).size().sort_values(ascending=False).head(8)
    s += f"\nlargest rockfall / ice-fall episodes (events per episode)\n{big.to_string()}\n"
    open(OUT, "w").write(s)
    print(s)


def build():
    D = load_old()
    unsure = D.source.eq("flow log") & D.note.astype(str).str.contains(r"\?") & D.cls.isin(["rockfall", "ice fall"])
    N = load_nps()
    V = pd.concat([D[~unsure], N[[c for c in D.columns if c in N.columns]]], ignore_index=True)
    V["episode"] = episodes(V)
    s, P = table(V, f"references v2 (dropped {unsure.sum()} uncertain flow-log rockfall/ice-fall, added {len(N)} NPS events)")
    nps = V.source.eq("NPS").to_numpy()
    hit = np.mean([p[nps] == V.cls.to_numpy()[nps] for p in P[True]], axis=0)
    r = V[nps][["id", "cls"]].assign(correct_share=hit.round(2))
    s += f"\nNPS events, episode held out (share of seeds correct)\n{r.groupby('cls').correct_share.mean().round(2).to_string()}\n"
    open(OUT, "a").write("\n" + s)
    V.drop(columns=COLS).to_csv(os.path.join(F.W, "refs_v2.csv"), index=False)
    V.to_csv(os.path.join(F.W, "features_v2.csv"), index=False)
    print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cv", "build", "merged", "binary"])
    {"cv": cv, "build": build, "merged": lambda: None, "binary": lambda: None}[ap.parse_args().step]()


def merged():
    """Where do rockfalls and ice falls go, and does one merged 'rock/ice fall' class survive episode hold-out?"""
    V = pd.read_csv(os.path.join(F.W, "features_v2.csv"))
    preds = [recall(V, True, s) for s in range(N_REP)]
    conf = pd.crosstab(np.tile(V.cls, N_REP), np.concatenate(preds), normalize="index").round(2)
    s = f"\nreferences v2, episode held out: where each class goes (row shares)\n{conf.to_string()}\n"
    M = V.assign(cls=V.cls.replace({"rockfall": "rock/ice fall", "ice fall": "rock/ice fall"}))
    t, _ = table(M, "merged rock/ice fall (5 classes)")
    s += "\n" + t
    from sklearn.ensemble import RandomForestClassifier
    B = M[M.cls.isin(["rock/ice fall", "icequake", "summit LF"])].copy()
    B["cls"] = np.where(B.cls == "rock/ice fall", "rock/ice fall", "quake")
    t, _ = table(B, "rock/ice fall vs quakes (icequake + summit LF)")
    s += "\n" + t
    open(OUT, "a").write(s)
    print(s)


if __name__ == "__main__" and sys.argv[1:] == ["merged"]:
    merged()


def binary():
    """The earlier headline (rockfall vs snow avalanche 0.75-0.81) under episode hold-out, old and v2 references."""
    s = ""
    for name, D in [("old", load_old()), ("v2", pd.read_csv(os.path.join(F.W, "features_v2.csv")))]:
        D = D[D.cls.isin(["rockfall", "snow avalanche"])].reset_index(drop=True)
        D["episode"] = episodes(D)
        t, _ = table(D, f"rockfall vs snow avalanche, {name} references")
        s += "\n" + t
    open(OUT, "a").write(s)
    print(s)


if __name__ == "__main__" and sys.argv[1:] == ["binary"]:
    binary()
