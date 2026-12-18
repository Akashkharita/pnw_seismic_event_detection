"""v13 (linear min-max spectrogram input) against v14 (the same training with a dB input, --logspec; C51) at RCS and
LO2, on the checks of the 2022 su investigation:
  counted:  400 random counted RCS + LO2 events per era (v13_bury/events.csv): pair su share 2018-21 vs 2022-25,
            on quiet and on noisy LO2 days (data/station_qc/lo2_noisy_days.csv, 1-2 Hz hum),
  pnsn:     PNSN analyst su and eq <= 20 km (up to 300 per era each) and px at any distance (all) where RCS or LO2
            took part, on usable pair days: each station's own vote against the analyst, per era,
  review:   the 40 blind-review events (small_review/scored.csv): pair label against the reviewer's confident answers.

  ~/miniconda3/envs/surface/bin/python src/trends/v14_compare.py prep
  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/v14_compare.py run
  ~/miniconda3/envs/surface/bin/python src/trends/v14_compare.py report
Out: /data/wsd01/ak287/trends/v14_compare/{events.csv, rows.csv}; data/trends/v14_compare.txt / .json
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
ROOT = os.path.join(HERE, "..", "..")
OUT = "/data/wsd01/ak287/trends/v14_compare"
STA = ["UW.RCS", "UW.LO2"]
MODELS = ["v13=" + os.path.join(ROOT, "models", "quakexnet_v13", "best.pt"),
          "v14=" + os.path.join(ROOT, "models", "quakexnet_v14_logspec", "best.pt")]
T_OFF = 25
P = ["p_eq", "p_px", "p_su"]


def era(y):
    return np.where(np.asarray(y) <= 2021, "2018-21", "2022-25")


def prep():
    os.makedirs(OUT, exist_ok=True)
    ev = pd.read_csv(os.path.join(ROOT, "data", "catalog_v2", "events.csv"), usecols=["event_id", "t", "stations"])
    ev["id"] = "v2_" + ev.event_id.astype(str)
    ev = ev.set_index("id")
    sets = []
    c = pd.read_csv("/data/wsd01/ak287/trends/v13_bury/events.csv")[["id", "day", "year", "label"]]
    sets.append(c.assign(set="counted", truth=c.label).drop(columns="label"))
    ud = set(pd.read_csv("/data/wsd01/ak287/trends/usable_pair_days.csv").day)
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id", "year"])
    p = p[p.cat_id.notna() & p.year.between(2018, 2025)].drop_duplicates("evid")
    p["day"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    p = p[p.day.isin(ud) & p.cat_id.isin(ev.index)]
    p = p[p.cat_id.map(ev.stations).fillna("").str.contains("UW.LO2|UW.RCS")]
    p["era"] = era(p.year)
    for c_, cond, n in [("su", p.dist <= 20, 300), ("eq", p.dist <= 20, 300), ("px", p.dist <= 1000, 10000)]:
        g = p[(p.etype == c_) & cond]
        g = g.groupby("era", group_keys=False).apply(lambda x: x.sample(min(n, len(x)), random_state=0))
        sets.append(pd.DataFrame(dict(id=g.cat_id, day=g.day, year=g.year, set="pnsn", truth=c_)))
    r = pd.read_csv("/data/wsd01/ak287/trends/small_review/scored.csv")
    sets.append(pd.DataFrame(dict(id=r.id, day=r.day.astype(str).str[:10], year=pd.to_datetime(r.day).dt.year, set="review", truth=r.answer)))
    E = pd.concat(sets, ignore_index=True)
    E["tcat"] = E.id.map(ev.t)
    E = E.dropna(subset=["tcat"])
    E.to_csv(os.path.join(OUT, "events.csv"), index=False)
    print(E.groupby(["set", "truth"]).size().to_string())


def cut_day(args):
    import relabel_stream as RS
    import event_net as EN
    day, rows = args
    out = []
    for ns in STA:
        try:
            raw = RS.read_station(ns, day)
        except Exception:
            continue
        for r in rows:
            t = RS.utc(pd.Timestamp(r["tcat"]) - pd.Timedelta(T_OFF, "s"))
            try:
                s = EN.station_arrays(RS.window(raw, t - EN.PRE - 20, t + EN.POST + 20), t)
            except Exception:
                s = None
            if s is not None:
                out.append((r["id"], ns, np.asarray(s[1], np.float32), s[2]))
    return out


def run():
    from event_net import qxn_event, load_qxn
    E = pd.read_csv(os.path.join(OUT, "events.csv")).drop_duplicates("id")
    f = os.path.join(OUT, "rows.csv")
    jobs = [(d, g[["id", "tcat"]].to_dict("records")) for d, g in E.groupby("day")]
    rows = []
    with Pool(8) as pool:                         # workers forked before CUDA starts here
        ms = load_qxn(MODELS)
        for k, recs in enumerate(pool.imap_unordered(cut_day, jobs)):
            for i, ns, v, a in recs:
                rows += qxn_event(i, dict(vel=v[None], amp=np.array([a]), stations=np.array([ns])), ms)
            if k % 100 == 0:
                print(k, "/", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(f, index=False)


def report():
    E = pd.read_csv(os.path.join(OUT, "events.csv"))
    R = pd.read_csv(os.path.join(OUT, "rows.csv"))
    R["vote"] = np.array(["eq", "px", "su"])[R[P].to_numpy().argmax(1)]
    T, out = [], {}

    def pair(ids):
        g = R[R.id.isin(ids)]
        n2 = g.groupby(["id", "model"]).station.nunique()
        s = g.groupby(["id", "model"])[P].sum()[n2 == 2]
        return pd.Series(np.array(["eq", "px", "su"])[s.to_numpy().argmax(1)], index=s.index)

    c = E[E.set == "counted"].copy()
    c["era"] = era(c.year)
    N = pd.read_csv(os.path.join(ROOT, "data", "station_qc", "lo2_noisy_days.csv")).set_index("day").above_db
    c["noisy"] = c.day.map(N).fillna(0) > 5
    L = pair(set(c.id)).unstack()
    c = c.join(L, on="id")
    T.append("1. counted events: pair su share 2018-21 | 2022-25 (catalog label in brackets), all / quiet LO2 days / noisy LO2 days")
    out["counted"] = {}
    for m in ["v13", "v14"]:
        s = []
        for name, h in [("all", c), ("quiet", c[~c.noisy]), ("noisy", c[c.noisy])]:
            v = h.groupby("era")[m].apply(lambda x: (x == "su").mean())
            out["counted"][f"{m} {name}"] = v.round(3).to_dict()
            s.append(f"{name} {v.get('2018-21', np.nan):.2f} | {v.get('2022-25', np.nan):.2f}")
        T.append(f"  {m}: " + "   ".join(s))
    cat = c.groupby("era").truth.apply(lambda x: (x == "su").mean())
    T.append(f"  (catalog label: {cat.get('2018-21'):.2f} | {cat.get('2022-25'):.2f})")
    v = c.groupby("era")[["v13", "v14"]].apply(lambda h: pd.crosstab(h.v13, h.v14))
    T.append("  v13 (rows) x v14 (columns) pair labels:\n" + v.to_string())

    p = E[E.set == "pnsn"].copy()
    p["era"] = era(p.year)
    g = R.merge(p[["id", "truth", "era"]], on="id")
    T.append("\n2. PNSN analyst events: own vote = analyst class, per station, 2018-21 | 2022-25 (n)")
    out["pnsn"] = {}
    for (t, ns), h in g.groupby(["truth", "station"]):
        s = []
        for m in ["v13", "v14"]:
            hm = h[h.model == m]
            v = hm.groupby("era").apply(lambda x: ((x.vote == t).mean(), len(x)))
            out["pnsn"][f"{t} {ns} {m}"] = {k: [round(float(a), 3), int(b)] for k, (a, b) in v.items()}
            s.append(f"{m} " + " | ".join(f"{a:.2f} ({b})" for a, b in v))
        T.append(f"  {t} {ns}: " + "    ".join(s))
    T.append("   px votes on analyst su at LO2 (the hum effect): " + "  ".join(
        f"{m} {(g[(g.truth == 'su') & (g.station == 'UW.LO2') & (g.model == m)].vote == 'px').mean():.2f}" for m in ["v13", "v14"]))

    r = E[E.set == "review"].copy()
    r = r[r.truth.isin(["su", "eq", "px", "noise"])]
    L = pair(set(r.id)).unstack()
    r = r.join(L, on="id").merge(pd.read_csv("/data/wsd01/ak287/trends/small_review/scored.csv")[["id", "era", "group"]], on="id")
    T.append("\n3. blind review (confident answers): share where the pair label is su, by reviewer answer and era")
    out["review"] = {}
    for (e, t), h in r.groupby(["era", "truth"]):
        o = {m: round(float((h[m] == "su").mean()), 2) for m in ["v13", "v14"]}
        out["review"][f"{e} {t}"] = dict(n=len(h), **o)
        T.append(f"  {e} reviewer {t:5s} (n={len(h):2d}): v13 su {o['v13']:.2f}   v14 su {o['v14']:.2f}")
    open(os.path.join(ROOT, "data", "trends", "v14_compare.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(ROOT, "data", "trends", "v14_compare.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    {"prep": prep, "run": run, "report": report}[sys.argv[1]]()
