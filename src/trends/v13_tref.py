"""Does the network growth of Sep 2022 (about a dozen new CC stations) move the event reference time v13 cuts its
windows around, and is that what makes v13 call RCS + LO2 su px after 2022?

The catalog event time t is the median detection peak over all stations of the event; v13 cuts RCS and LO2 around
tref = t - 25 s (relabel_stream). With more, and differently placed, stations the median can move away from the
arrival at RCS and LO2. Same events as v13_probe.py (raw v3 su at both stations, past the size cut; pair_trace.py),
v13 own votes at RCS and LO2 with tref from
  cat:   the catalog t (production),
  lo2:   the LO2 detection peak (pair_raw.py; the network-free reference),
and the pair label (sum over the two stations) for each. Also the offset catalog t - LO2 peak and the catalog n_sta.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/v13_tref.py
  ~/miniconda3/envs/surface/bin/python src/trends/v13_tref.py --report
Out: /data/wsd01/ak287/trends/v13_tref/rows.csv; data/trends/v13_tref.txt / .json
"""
import os, sys, argparse, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
OUT = "/data/wsd01/ak287/trends/v13_tref"
STA = ["UW.RCS", "UW.LO2"]
T_OFF = 25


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
            for ref, tt in [("cat", r["tcat"]), ("lo2", r["tlo2"])]:
                t = RS.utc(pd.Timestamp(tt) - pd.Timedelta(T_OFF, "s"))
                try:
                    s = EN.station_arrays(RS.window(raw, t - EN.PRE - 20, t + EN.POST + 20), t)
                except Exception:
                    s = None
                if s is not None:
                    out.append(dict(id=r["id"], station=ns, ref=ref, vel=np.asarray(s[1], np.float32), amp=s[2]))
    return out


def run():
    import relabel_stream as RS
    from event_net import qxn_event, load_qxn
    os.makedirs(OUT, exist_ok=True)
    P = pd.read_csv("/data/wsd01/ak287/trends/pair_trace.csv")
    P = P[P.s4 & (P.c_lo2 == "su") & (P.c_rcs == "su") & P.year.between(2018, 2025)].copy()
    ev = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "t", "n_sta"])
    ev["id"] = "v2_" + ev.event_id.astype(str)
    P = P.merge(ev.rename(columns={"t": "tcat"})[["id", "tcat", "n_sta"]], on="id")
    P["tlo2"] = pd.to_datetime(P.t, unit="s", utc=True).astype(str)
    P["day"] = P.day.astype(str).str[:10]
    P[["id", "day", "year", "era", "tcat", "tlo2", "n_sta", "v13"]].to_csv(os.path.join(OUT, "events.csv"), index=False)
    f = os.path.join(OUT, "rows.csv")
    if os.path.exists(f):
        os.remove(f)
    jobs = [(d, g[["id", "tcat", "tlo2"]].to_dict("records")) for d, g in P.groupby("day")]
    with Pool(8) as pool:                         # workers forked before CUDA starts here
        ms = load_qxn(RS.QXN)
        for k, recs in enumerate(pool.imap_unordered(cut_day, jobs)):
            rows = []
            for r in recs:
                for x in qxn_event(r["id"], dict(vel=r["vel"][None], amp=np.array([r["amp"]]), stations=np.array([r["station"]])), ms):
                    x.update(ref=r["ref"]); rows.append(x)
            if rows:
                pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
            if k % 50 == 0:
                print(k, "/", len(jobs), flush=True)
    open(os.path.join(OUT, "DONE"), "w").write("done\n")


def report():
    from scipy.stats import fisher_exact
    E = pd.read_csv(os.path.join(OUT, "events.csv"))
    R = pd.read_csv(os.path.join(OUT, "rows.csv"))
    R = R[R.model == "v13"].merge(E[["id", "era", "year", "n_sta", "tcat", "tlo2"]], on="id")
    E["dt"] = (pd.to_datetime(E.tcat, utc=True, format="ISO8601") - pd.to_datetime(E.tlo2, utc=True, format="ISO8601")).dt.total_seconds()
    C = ["p_eq", "p_px", "p_su"]
    T, out = [f"events {E.id.nunique()} (2018-21 {int((E.era == '2018-21').sum())}, 2022-25 {int((E.era == '2022-25').sum())})"], {}
    T.append("\ncatalog t minus LO2 peak (s): median [abs > 10 s share]; catalog n_sta median")
    for e, g in E.groupby("era"):
        T.append(f"  {e}: {g.dt.median():+.1f}  [{(g.dt.abs() > 10).mean():.2f}]   n_sta {g.n_sta.median():.0f}")
    T.append("\npair label su share (sum over RCS + LO2) and own su votes, by tref source")
    for ref, g in R.groupby("ref"):
        s = g.groupby(["id", "era"])[C].sum().reset_index()
        s["su"] = s[C].to_numpy().argmax(1) == 2
        o = {e: (round(float(h.su.mean()), 3), len(h)) for e, h in s.groupby("era")}
        tab = [[int(h.su.sum()), int((~h.su).sum())] for _, h in s.groupby("era")]
        pv = float(fisher_exact(tab).pvalue)
        own = {f"{ns} {e}": round(float((h[C].to_numpy().argmax(1) == 2).mean()), 3) for (ns, e), h in g.groupby(["station", "era"])}
        out[ref] = dict(pair=o, fisher_p=round(pv, 3), own=own)
        T.append(f"  tref {ref}: pair su " + "  ".join(f"{e} {v[0]:.2f} (n={v[1]})" for e, v in o.items()) + f"  Fisher p {pv:.3f}")
        T.append("      own su vote " + "  ".join(f"{k} {v:.2f}" for k, v in own.items()))
    s = R.groupby(["id", "ref"])[C].sum().reset_index()
    s["su"] = s[C].to_numpy().argmax(1) == 2
    W = s.pivot(index="id", columns="ref", values="su").dropna().join(E.set_index("id")[["era", "dt"]])
    T.append("\nper event, catalog-tref label -> LO2-tref label (pair), by era")
    for e, g in W.groupby("era"):
        T.append(f"  {e}: not-su -> su {int(((~g.cat.astype(bool)) & g.lo2.astype(bool)).sum())}, su -> not-su {int((g.cat.astype(bool) & ~g.lo2.astype(bool)).sum())}, n {len(g)}")
    W["far"] = W.dt.abs() > 10
    T.append("pair su (catalog tref) by |catalog t - LO2 peak| > 10 s:  " + "  ".join(
        f"{e} far {g.cat[g.far].astype(bool).mean():.2f} (n={int(g.far.sum())}) near {g.cat[~g.far].astype(bool).mean():.2f} (n={int((~g.far).sum())})" for e, g in W.groupby("era")))
    open(os.path.join(HERE, "..", "..", "data", "trends", "v13_tref.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(HERE, "..", "..", "data", "trends", "v13_tref.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true")
    report() if a.parse_args().report else run()
