"""Blind review of the events the two labellers disagree on: are the 2022-25 "disagreements" surface events?
From the traced RCS + LO2 pairs (pair_trace.py: LO2 snr >= 5, counted by the catalog, past the size cut), on days
LO2's 1-2 Hz noise is normal (lo2_noisy_days.csv, the known cause left out), the raw v3 detector says su at both
stations, and v13's pair label is
  disagree: px or eq   (N_DIS per era),
  agree:    su         (N_AGR per era, as a hidden control),
for 2018-21 and 2022-25, seed 0. RCS and LO2 Z (1-20 Hz) and spectrograms, tref-30 .. +90 s (drift_review.fig).
If people call the 2022-25 disagreements su as often as the 2018-21 ones, v13 is wrong after 2022; if less, the
events changed.

  ~/miniconda3/envs/surface/bin/python src/trends/small_review.py          (then dashboard/small_review/build.py)
  ~/miniconda3/envs/surface/bin/python src/trends/small_review.py score <answers dir>
Out: /data/wsd01/ak287/trends/small_review/{events.csv, key.csv, fig/}; data/trends/small_review.txt / .json (score)
"""
import os, sys, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
import drift_review

OUT = "/data/wsd01/ak287/trends/small_review"
N_DIS, N_AGR = 15, 5
ERA = {"2018-21": (2018, 2021), "2022-25": (2022, 2025)}


def fig_one(r):
    drift_review.OUT = OUT
    return drift_review.fig(r)


def sample():
    os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
    P = pd.read_csv("/data/wsd01/ak287/trends/pair_trace.csv")
    P = P[P.s4 & (P.c_lo2 == "su") & (P.c_rcs == "su") & P.year.between(2018, 2025)].copy()
    N = pd.read_csv(os.path.join(TR, "..", "station_qc", "lo2_noisy_days.csv")).set_index("day").above_db
    P["day"] = P.day.astype(str).str[:10]
    P = P[P.day.map(N).fillna(99) <= 5]
    P["group"] = np.where(P.v13 == "su", "agree", "disagree")
    rng = np.random.default_rng(0)
    rows = []
    for e, (a, b) in ERA.items():
        for grp, n in [("disagree", N_DIS + 4), ("agree", N_AGR + 2)]:            # spares for events without data
            g = P[P.year.between(a, b) & (P.group == grp)]
            g = g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)].copy()
            g["era"] = e
            rows.append(g)
    X = pd.concat(rows).reset_index(drop=True)
    X["code"] = [f"S{i:03d}" for i in range(len(X))]
    with Pool(6) as p:
        ok = dict(p.map(fig_one, X[["code", "day", "id"]].to_dict("records")))
    X = X[X.code.map(ok)]
    X = pd.concat([g.head(N_DIS if grp == "disagree" else N_AGR) for (e, grp), g in X.groupby(["era", "group"])])
    X = X.sample(frac=1, random_state=1).reset_index(drop=True)
    X["page"] = [f"R{i + 1:02d}" for i in range(len(X))]
    X[["page", "code", "id", "day", "era", "group", "v13", "c_lo2", "c_rcs", "snr_lo2"]].to_csv(os.path.join(OUT, "key.csv"), index=False)
    print(X.groupby(["era", "group"]).size().to_string(), "\n", len(X), "events")


def score(d):
    K = pd.read_csv(os.path.join(OUT, "key.csv"))
    A = pd.DataFrame([dict(json.load(open(f)), code=os.path.basename(f)[:-5]) for f in glob.glob(os.path.join(d, "*.json"))])   # file name = page code
    K = K.merge(A[["code", "answer"] + (["note"] if "note" in A else [])].rename(columns={"code": "page"}), on="page", how="left")
    K.to_csv(os.path.join(OUT, "scored.csv"), index=False)
    T, out = [f"answered {K.answer.notna().sum()} / {len(K)}"], {}
    for (e, grp), g in K.groupby(["era", "group"]):
        v = g.answer.value_counts().to_dict()
        sure = g[g.answer.isin(["su", "eq", "px", "noise"])]
        o = dict(n=len(g), answers=v, su_of_sure=round(float((sure.answer == "su").mean()), 2) if len(sure) else None, n_sure=len(sure))
        out[f"{e} {grp}"] = o
        T.append(f"  {e} {grp:8s} (v13 {'su' if grp == 'agree' else 'px/eq'}): su share of confident answers {o['su_of_sure']} "
                 f"({o['n_sure']} confident of {o['n']})   all: {v}")
    open(os.path.join(TR, "small_review.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "small_review.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    score(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "score" else sample()
