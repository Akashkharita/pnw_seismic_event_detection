"""Step 3 of the trend work: event labels from the four old sites only, vertical channel only, so the label input is
the same in every year. Two things change the labels as the network grows: (1) new stations join the sum_prob vote,
and (2) the old sites themselves changed sensors (FMW EHZ -> HH 3-comp in 2018, RER EHZ -> HH 3-comp in 2022) and
QuakeXNet leans px on 3-component input. Here every event that >= 3 old sites detected is re-run through QuakeXNet v13
on UW.RCS, UW.RER, UW.FMW and UW.LO2 (EHZ all years; LON, 3-comp BH/HH, is left out) with E and N set to zero, as the
model sees a single-component station. Label = sum_prob (argmax of the per-station eq/px/su probabilities summed).

  stream (GPU; seisbench-310 env as relabel_stream.py; resumable, one dir per day with a DONE file):
    PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python \
        src/trends/old_labels.py stream --start 2010-01-01 --end 2026-01-01
      days/<date>/qxn.csv (event_net qxn rows, Z only), DONE
  label (any env): labels.csv = id, day, n_sta, old_label, old sums, score, old sites' 3-comp label from relabel
"""
import os, sys, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
REPO = os.path.join(HERE, "..", "..")
OUT = "/data/wsd01/ak287/trends/old_labels"
RELABEL = "/data/wsd01/ak287/relabel"
OLD = ["UW.RCS", "UW.RER", "UW.FMW", "UW.LO2"]
SITE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}   # as sizes.py
K_OLD = 3
CL = ["eq", "px", "su"]


def events():
    """{day: events (id, tref)} with >= K_OLD old sites among the catalog_v2 detecting stations."""
    import relabel_stream as R
    c = pd.read_csv(os.path.join(REPO, "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    c["n_old"] = c.stations.fillna("").map(lambda x: len({SITE[k] for k in x.split(",") if k in SITE}))
    keep = set("v2_" + c.event_id[c.n_old >= K_OLD].astype(str))
    return {d: g[g.id.isin(keep)][["id", "tref"]].reset_index(drop=True) for d, g in R.catalog_days().items()}


def cut_z(args):
    """relabel_stream.cut_station, then E and N zeroed: [(event index, vel, amp)]."""
    import relabel_stream as R
    ns, out = R.cut_station(args)[:2]
    rows = []
    for i, x, v, a in out:
        v = v.copy(); v[:2] = 0                              # vel is ENZ: keep Z only
        rows.append((i, v, a))
    return ns, rows


def stream(out, start, end, procs, ahead=6):
    import relabel_stream as R
    from event_net import load_qxn, qxn_event
    pool = Pool(procs, R.init_worker, (Semaphore(6),))     # before CUDA starts
    ms = load_qxn(R.QXN)
    cat = events()
    days = [d for d in pd.date_range(start, end, inclusive="left").strftime("%Y-%m-%d")
            if d in cat and len(cat[d]) and not os.path.exists(os.path.join(out, "days", d, "DONE"))]
    jobs = {}

    def submit(k):
        if k < len(days):
            jobs[k] = pool.map_async(cut_z, [(ns, days[k], cat[days[k]].tref.tolist()) for ns in OLD], chunksize=1)
    for k in range(ahead):
        submit(k)
    t0 = time.time()
    for k, day in enumerate(days):
        cut = jobs.pop(k).get()
        submit(k + ahead)
        ev = cat[day]
        if not any(r for _, r in cut):                     # no data at all: left unfinished, retried next run
            print(day, "NODATA", flush=True)
            continue
        per = [dict(vel=[], amp=[], stations=[]) for _ in range(len(ev))]
        for ns, rows in cut:
            for i, v, a in rows:
                per[i]["vel"].append(v); per[i]["amp"].append(a); per[i]["stations"].append(ns)
        qr = []
        for r, z in zip(ev.itertuples(), per):
            if z["stations"]:
                qr += qxn_event(r.id, dict(vel=np.array(z["vel"]), amp=np.array(z["amp"]), stations=np.array(z["stations"])), ms)
        d = os.path.join(out, "days", day)
        os.makedirs(d, exist_ok=True)
        pd.DataFrame(qr).to_csv(os.path.join(d, "qxn.csv"), index=False)
        open(os.path.join(d, "DONE"), "w").write(f"{len(ev)} events\n")
        print(day, len(ev), f"{time.time() - t0:.0f} s", flush=True)


def sum_prob(q):
    """Per event: n_sta, label = argmax of summed eq/px/su, the sums, score = margin / sqrt(n_sta)."""
    s = q.groupby("id")[["p_eq", "p_px", "p_su"]].sum()
    n = q.groupby("id").size()
    v = s.to_numpy(); top = np.sort(v, 1)
    return pd.DataFrame(dict(n_sta=n, label=np.array(CL)[v.argmax(1)], sum_eq=s.p_eq.round(3), sum_px=s.p_px.round(3),
                             sum_su=s.p_su.round(3), score=((top[:, -1] - top[:, -2]) / np.sqrt(n)).round(3)))


def label(out):
    """labels.csv: the Z-only old-site label, and the same rule on the relabel run's rows of the same 4 stations
    (3-comp where the station had it) for comparison."""
    import glob
    A, B = [], []
    for f in sorted(glob.glob(os.path.join(out, "days", "*", "qxn.csv"))):
        if os.path.getsize(f) < 2:
            continue
        day = os.path.basename(os.path.dirname(f))
        q = pd.read_csv(f)
        A.append(sum_prob(q).assign(day=day))
        r = os.path.join(RELABEL, "days", day, "qxn.csv")
        if os.path.exists(r):
            x = pd.read_csv(r)
            x = x[(x.model == "v13") & x.station.isin(OLD) & x.id.isin(q.id)]
            if len(x):
                B.append(sum_prob(x))
    A = pd.concat(A).rename_axis("id").reset_index()
    B = pd.concat(B).rename_axis("id").reset_index()[["id", "label", "n_sta"]].rename(columns={"label": "label_3c", "n_sta": "n_sta_3c"})
    L = A.merge(B, on="id", how="left")
    L.to_csv(os.path.join(out, "labels.csv"), index=False)
    print(len(L), "events;", pd.crosstab(L.label_3c, L.label).to_string(), sep="\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stream", "label"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--start", default="2010-01-01"); ap.add_argument("--end", default="2026-01-01")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "stream":
        stream(a.out, a.start, a.end, a.procs)
    else:
        label(a.out)


if __name__ == "__main__":
    main()
