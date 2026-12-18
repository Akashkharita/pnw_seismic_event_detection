"""What does v13 see differently after 2022? The traced RCS + LO2 pairs that the raw detector calls su at both
stations and that pass the catalog size cut (pair_trace.py, stage 4), every one, re-run through v13 three ways:
  prod:   the production input (relabel_stream.read_station + window: pnwstore up to 2022, IRIS after),
  iris:   the same window requested from IRIS for every year (as production does after 2022), so the 2018-22 events
          get the post-2022 data path,
  zonly:  the production input with the horizontals zeroed (v13 may lean on the E/N components).
Also per station and path: the channels and components present, the band, and the velocity peak.
If v13 su drops for 2018-21 events on the IRIS path, the data path makes the step; if Z-only removes the era gap,
the horizontals do.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python \
      src/trends/v13_probe.py
Out: /data/wsd01/ak287/trends/v13_probe/rows.csv (resumable), then summarise with --report (surface env is fine)
"""
import os, sys, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
OUT = "/data/wsd01/ak287/trends/v13_probe"
STA = ["UW.RCS", "UW.LO2"]
T_OFF = 25


def arrays(st, t):
    from event_net import station_arrays
    ch = sorted({tr.stats.channel for tr in st})
    s = station_arrays(st, t)
    return s, ",".join(ch)


def iris_window(ns, a, b):
    import io, obspy
    import relabel_stream as RS
    net, sta = ns.split(".")
    buf = RS.iris_get(net, sta, a, b)
    if not buf:
        return obspy.Stream()
    return obspy.read(io.BytesIO(buf)).trim(a, b, nearest_sample=False)


def run():
    import threading
    import relabel_stream as RS
    from event_net import qxn_event, load_qxn, PRE, POST
    RS.IRIS_LOCK = threading.Semaphore(4)
    os.makedirs(OUT, exist_ok=True)
    P = pd.read_csv("/data/wsd01/ak287/trends/pair_trace.csv")   # csv copy: the seisbench env has no parquet engine
    P = P[(P.c_lo2 == "su") & (P.c_rcs == "su") & P.s4].copy()
    ev = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "t"])
    ev["id"] = "v2_" + ev.event_id.astype(str)
    P = P.merge(ev[["id", "t"]].rename(columns={"t": "tcat"}), on="id")
    f = os.path.join(OUT, "rows.csv")
    done = set(pd.read_csv(f).id) if os.path.exists(f) else set()
    ms = load_qxn(RS.QXN)
    raws = {}
    for k, r in enumerate(P.sort_values("day").itertuples()):
        if r.id in done:
            continue
        t = RS.utc(pd.Timestamp(r.tcat) - pd.Timedelta(T_OFF, "s"))
        day = str(r.day)[:10]
        rows = []
        for path in ["prod", "iris", "zonly"]:
            vel, amp, sts, meta = [], [], [], {}
            for ns in STA:
                try:
                    if path == "iris":
                        st = iris_window(ns, t - PRE - 20, t + POST + 20)
                    else:
                        key = (ns, day)
                        if key not in raws:
                            raws.clear() if len(raws) > 8 else None
                            raws[key] = RS.read_station(ns, day)
                        st = RS.window(raws[key], t - PRE - 20, t + POST + 20)
                    s, ch = arrays(st, t)
                except Exception as e:
                    s, ch = None, f"error {type(e).__name__}"
                meta[ns] = ch
                if s is None:
                    continue
                v = np.array(s[1], np.float32)
                if path == "zonly":
                    v[:2] = 0
                vel.append(v); amp.append(s[2]); sts.append(ns)
            if not sts:
                continue
            q = qxn_event(r.id, dict(vel=np.stack(vel), amp=np.array(amp), stations=np.array(sts)), ms)
            for x, v in zip(q, vel):
                x.update(path=path, era=r.era, year=r.year, day=day, channels=meta[x["station"]],
                         ncomp=int((np.abs(v).max(1) > 0).sum()), v13_cat=r.v13)
                rows.append(x)
        if rows:
            pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
        print(k, r.id, day, flush=True)
    open(os.path.join(OUT, "DONE"), "w").write("done\n")


def report():
    R = pd.read_csv(os.path.join(OUT, "rows.csv"))
    R = R[R.model == "v13"]
    R["su"] = R[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1) == 2
    T = [f"events {R.id.nunique()}, rows {len(R)}"]
    T.append("\nmean p_su / p_px and own-station su vote, by path, era and station")
    for (ns, path), g in R.groupby(["station", "path"]):
        for e, h in g.groupby("era"):
            T.append(f"  {ns:7s} {path:5s} {e}: n={len(h):3d}  p_su {h.p_su.mean():.3f}  p_px {h.p_px.mean():.3f}  su vote {h.su.mean():.2f}  "
                     f"3-comp {(h.ncomp == 3).mean():.2f}")
    T.append("\npair label (sum over the two stations) su share, by path and era")
    for path, g in R.groupby("path"):
        s = g.groupby(["id", "era"])[["p_eq", "p_px", "p_su"]].sum().reset_index()
        s["su"] = s[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1) == 2
        T.append(f"  {path:5s} " + "  ".join(f"{e} {h.su.mean():.2f} (n={len(h)})" for e, h in s.groupby("era")))
    T.append("\nchannels by station and era (prod path)")
    for (ns, e), g in R[R.path == "prod"].groupby(["station", "era"]):
        T.append(f"  {ns} {e}: " + str(g.channels.value_counts().head(4).to_dict()))
    T.append("\nsame event, iris minus prod p_su (2018-22 events, both paths present)")
    W = R.pivot_table(index=["id", "station", "era"], columns="path", values="p_su").dropna().reset_index()
    for (ns, e), g in W.groupby(["station", "era"]):
        d = g.iris - g["prod"]
        T.append(f"  {ns} {e}: n={len(g)} median {d.median():+.3f}  mean {d.mean():+.3f}  |d|>0.1 {(d.abs() > 0.1).mean():.2f}")
    txt = os.path.join(HERE, "..", "..", "data", "trends", "v13_probe.txt")
    open(txt, "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true")
    report() if a.parse_args().report else run()
