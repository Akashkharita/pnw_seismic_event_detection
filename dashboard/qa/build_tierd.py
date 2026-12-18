"""Data for the Q&A dashboard's tier-D question: real example groups (kept vs dropped by the 12 s onset rule) with
envelopes, detection peaks and envelope picks, plus why dropped groups were dropped (sample) and the v2->v3 funnel.
  ~/miniconda3/envs/surface/bin/python dashboard/qa/build_tierd.py
"""
import os, sys, json
import numpy as np, pandas as pd
R0 = "/home/ak287/pnw_seismic_event_detection"; sys.path.insert(0, f"{R0}/src/stations")
import event_split as ES
V3 = "/data/wsd01/ak287/catalog_v3"; ENV = f"{V3}/env"; OUT = f"{R0}/dashboard/qa/data"
rng = np.random.default_rng(3)

E = pd.read_csv(f"{V3}/catalog/events.csv")
E["t1"] = pd.to_datetime(E.t_first, utc=True, format="ISO8601").astype("int64") / 1e9
E["t2"] = pd.to_datetime(E.t_last, utc=True, format="ISO8601").astype("int64") / 1e9
S = pd.read_csv(f"{V3}/split/split.csv")
drop_ids = set(S[S.onset.isna()].event_id)
E["dropped"] = E.event_id.isin(drop_ids)
M = pd.read_csv(f"{V3}/catalog/members.csv.gz")
T = pd.read_csv(f"{V3}/events_tiers.csv", usecols=["event_id", "parent", "tier", "n_sta", "onset", "stations"])
L = pd.read_csv("/data/wsd01/ak287/relabel_v3/labels.csv", usecols=["event_id", "label"]); T = T.merge(L, on="event_id")


def trace(sta, a, b):
    x = []
    for day in sorted({pd.Timestamp(t, unit="s").strftime("%Y%m%d") for t in (a - ES.NOISE_S, b)}):
        e = ES.env(ENV, sta, day)
        if e is not None: x.append(e)
    if not x: return None
    t = np.concatenate([e0 + np.arange(len(l)) for e0, l in x]); l = np.concatenate([l for _, l in x]).astype(float)
    nz = l[(t >= a - ES.NOISE_S) & (t < a) & np.isfinite(l)]
    if len(nz) < ES.NOISE_S / 2: return None
    w = (t >= a) & (t <= b); db = 10 * (l[w] - np.median(nz))
    return t[w], np.where(np.isfinite(db), db, 0)


def example(r, why):
    stas = r.stations.split(","); a, b = r.t1 - ES.PRE_S, r.t2 + ES.POST_S
    mem = M[M.event_id == r.event_id].groupby("sta").tp.min()
    rows = []
    for s in stas:
        tr = trace(s, a, b)
        if tr is None: continue
        rows.append(dict(sta=s.split(".")[1], db=[round(float(v), 1) for v in tr[1]], t0=float(tr[0][0] - a),
                         peak=float(mem.get(s, np.nan) - a) if s in mem else None,
                         picks=[[round(t - a, 1), round(sz, 1)] for t, sz in ES.picks(ENV, s, a, b)]))
    G = ES.split_group((r.event_id, stas, a, b, ENV))
    subs = [dict(onset=round(g["onset"] - a, 1), stations=[x.split(".")[1] for x in g["stations"].split(",")]) for g in G if g["n_core"]]
    rows.sort(key=lambda x: (min([p[0] for p in x["picks"]], default=1e9), x["peak"] or 1e9))
    return dict(id=int(r.event_id), why=why, start_utc=pd.Timestamp(a, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
                span=float(b - a), stage1=r.label, n_members=len(stas), stations=rows, subs=subs, dropped=bool(r.dropped))


def classify(r):
    stas = r.stations.split(","); a, b = r.t1 - ES.PRE_S, r.t2 + ES.POST_S
    P = {s: ES.picks(ENV, s, a, b) for s in stas}
    n = sum(1 for v in P.values() if v)
    if n == 0: return "quiet"
    if n < 3: return "few"
    return "scattered"

# examples: 2023 Jul-Sep (core network healthy, summer su season)
win = (E.t1 >= pd.Timestamp("2023-07-01").timestamp()) & (E.t1 < pd.Timestamp("2023-10-01").timestamp())
K = T[(T.tier == "A") & (T.label == "su") & T.n_sta.between(8, 10)]
kp = E[win & E.event_id.isin(K.parent) & ~E.dropped & (E.n_sta.between(8, 10))]
kp = kp[kp.event_id.isin(T.groupby("parent").size().loc[lambda s: s == 1].index)]
ex_keep = None
for r in kp.sample(40, random_state=1).itertuples():
    x = example(r, "kept")
    if len(x["subs"]) == 1 and len(x["subs"][0]["stations"]) >= 8: ex_keep = x; break
cand = E[win & E.dropped & (E.n_sta == 3)].sample(300, random_state=2)
ex_scat = ex_quiet = None
for r in cand.itertuples():
    c = classify(r)
    if c == "scattered" and ex_scat is None: ex_scat = example(r, "scattered")
    if c == "quiet" and ex_quiet is None: ex_quiet = example(r, "quiet")
    if ex_scat and ex_quiet: break
big = E[win & E.dropped & (E.n_sta >= 6)].sample(30, random_state=4)
ex_big = None
for r in big.itertuples():
    if classify(r) == "scattered": ex_big = example(r, "big"); break

# why dropped: random sample over all years
smp = E[E.dropped].sample(1500, random_state=5)
why = pd.Series([classify(r) for r in smp.itertuples()]).value_counts().to_dict()

out = dict(
    funnel=[dict(step="v2 final (33 stations)", n=1553791), dict(step="v3 groups (16 stations, 80 s window)", n=int(len(E))),
            dict(step="after 12 s onset rule (split)", n=536564), dict(step="after removing duplicates", n=513211)],
    dropped=int(E.dropped.sum()), kept_groups=int((~E.dropped).sum()),
    by_members={int(k): dict(kept=int(v.get(False, 0)), dropped=int(v.get(True, 0))) for k, v in
                 E.groupby(E.n_sta.clip(upper=10)).dropped.value_counts().unstack(fill_value=0).to_dict("index").items()},
    stage1_dropped=E[E.dropped].label.value_counts().to_dict(), stage1_kept=E[~E.dropped].label.value_counts().to_dict(),
    why_sample=why, n_sample=1500,
    tiers=T.groupby(["tier", "label"]).size().unstack().fillna(0).astype(int).to_dict("index"),
    examples=[x for x in (ex_keep, ex_scat, ex_quiet, ex_big) if x])
json.dump(out, open(f"{OUT}/tierd.json", "w"), separators=(",", ":"))
print({k: v for k, v in out.items() if k not in ("examples",)})
print([(x["why"], x["id"], x["start_utc"], x["n_members"], len(x["subs"])) for x in out["examples"]])
