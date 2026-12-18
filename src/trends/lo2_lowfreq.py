"""Why does v13 at UW.LO2 (and RCS in 2024Q1) call PNSN analyst su "su" less often from 2022Q3? Two tests on PNSN su
within 20 km of the summit, on usable RCS + LO2 days, 2018-25, at RCS and LO2:
  spectra:  band power (median PSD, dB) of the pre-event noise (tref-100 .. -30 s) and of the event (tref-5 .. +60 s)
            in 1-2, 2-5, 5-10 and 10-20 Hz, on the v13 input (response-corrected velocity) and on raw counts, per quarter.
            A change in velocity but not in counts means the response correction; in both, the ground or the sensor.
  v13:      the station's own v13 vote four ways: vel (production), hp2 (velocity high-passed at 2 Hz),
            counts (the same pipeline without the response correction, as v3 sees it), and hp2 on counts.
If LO2's su vote returns with hp2 or counts after 2022, the 1-2 Hz band or the response correction drives the drop.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python \
      src/trends/lo2_lowfreq.py            (rows; resumable by day)
  ~/miniconda3/envs/surface/bin/python src/trends/lo2_lowfreq.py --report
  Same rows for PNSN eq / px (does the high-pass keep them?): add --etype eq --n 1200 / --etype px --maxdist 1000;
  then --classes writes data/trends/lo2_highpass_check.txt
Out: /data/wsd01/ak287/trends/lo2_lowfreq/rows.csv; data/trends/lo2_lowfreq.txt
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, ".."))
OUT = "/data/wsd01/ak287/trends/lo2_lowfreq"
STA = ["UW.RCS", "UW.LO2"]
T_OFF = 25
BANDS = [(1, 2), (2, 5), (5, 10), (10, 20)]


def bandpow(x, fs, a, b):
    import scipy.signal as ss
    seg = x[int(a * fs):int(b * fs)]
    f, P = ss.welch(seg - seg.mean(), fs=fs, nperseg=min(512, len(seg)))
    return {f"{lo}-{hi}": float(10 * np.log10(np.median(P[(f >= lo) & (f < hi)]) + 1e-40)) for lo, hi in BANDS}


def one_day(args):
    import relabel_stream as RS
    import event_net as EN
    import response
    day, rows = args
    real_tv = response.to_velocity
    out = []
    for ns in STA:
        try:
            raw = RS.read_station(ns, day)
        except Exception:
            continue
        for r in rows:
            t = RS.utc(pd.Timestamp(r["tcat"]) - pd.Timedelta(T_OFF, "s"))
            try:
                st = RS.window(raw, t - EN.PRE - 20, t + EN.POST + 20)
                response.to_velocity = real_tv
                sv = EN.station_arrays(st.copy(), t)
                response.to_velocity = lambda s, inv=None: s        # same pipeline, counts instead of velocity
                sc = EN.station_arrays(st.copy(), t)
            except Exception:
                sv = sc = None
            finally:
                response.to_velocity = real_tv
            if sv is None or sc is None:
                continue
            rec = dict(id=r["id"], station=ns, day=day, vel=np.asarray(sv[1], np.float32), vamp=sv[2],
                       cnt=np.asarray(sc[1], np.float32), camp=sc[2])
            for k, v, m in [("vel", sv[1], sv[2]), ("cnt", sc[1], sc[2])]:
                z = np.asarray(v[2], np.float64) * m
                for w, (a, b) in [("noise", (EN.PRE - 100, EN.PRE - 30)), ("event", (EN.PRE - 5, EN.PRE + 60))]:
                    rec.update({f"{k}_{w}_{bk}": bv for bk, bv in bandpow(z, EN.FS, a, b).items()})
            out.append(rec)
    return out


def hp(v, fs, fc=2.0):
    import scipy.signal as ss
    y = ss.sosfiltfilt(ss.butter(4, fc, "highpass", fs=fs, output="sos"), v.astype(np.float64), axis=-1)
    return (y / (np.abs(y).max() + 1e-30)).astype(np.float32)


def run(etype="su", maxdist=20.0, n=0):
    import threading
    import relabel_stream as RS
    import event_net as EN
    from event_net import qxn_event, load_qxn
    out = OUT if etype == "su" else os.path.join(OUT, etype)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, HERE)
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id", "year"])
    p = p[(p.dist <= maxdist) & (p.etype == etype) & p.cat_id.notna() & p.year.between(2018, 2025)].drop_duplicates("evid")
    p["day"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    ud = set(pd.read_csv("/data/wsd01/ak287/trends/usable_pair_days.csv").day)
    p = p[p.day.isin(ud)]
    ev = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "t"])
    ev["id"] = "v2_" + ev.event_id.astype(str)
    p = p.merge(ev.rename(columns={"t": "tcat", "id": "cat_id"})[["cat_id", "tcat"]], on="cat_id").rename(columns={"cat_id": "id"})
    if etype != "su":                             # eq / px: only events RCS or LO2 took part in, n drawn at random (seed 0)
        st = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
        st = st.set_index("v2_" + st.event_id.astype(str)).stations.fillna("")
        p = p[p.id.map(st).str.contains("UW.LO2|UW.RCS")]
        if n and len(p) > n:
            p = p.sample(n, random_state=0)
    f = os.path.join(out, "rows.csv")
    done = set(pd.read_csv(f).day) if os.path.exists(f) else set()
    jobs = [(d, g[["id", "tcat"]].to_dict("records")) for d, g in p.groupby("day") if d not in done]
    print(len(p), "events,", len(jobs), "days to do", flush=True)
    with Pool(8) as pool:                         # workers forked before CUDA starts in this process
        ms = load_qxn(RS.QXN)
        for k, recs in enumerate(pool.imap_unordered(one_day, jobs)):
            rows = []
            for rec in recs:
                for var, v, m in [("vel", rec["vel"], rec["vamp"]), ("hp2", hp(rec["vel"], EN.FS), rec["vamp"]),
                                  ("counts", rec["cnt"], rec["camp"]), ("counts_hp2", hp(rec["cnt"], EN.FS), rec["camp"])]:
                    q = qxn_event(rec["id"], dict(vel=v[None], amp=np.array([m]), stations=np.array([rec["station"]])), ms)
                    for x in q:
                        x.update(variant=var, day=rec["day"], **{c: rec[c] for c in rec if c.startswith(("vel_", "cnt_"))})
                        rows.append(x)
            if rows:
                pd.DataFrame(rows).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
            if k % 20 == 0:
                print(k, "/", len(jobs), flush=True)
    open(os.path.join(out, "DONE"), "w").write("done\n")


def report():
    R = pd.read_csv(os.path.join(OUT, "rows.csv"))
    R = R[R.model == "v13"]
    R["q"] = pd.to_datetime(R.day).dt.to_period("Q").astype(str)
    R["h"] = pd.to_datetime(R.day).dt.year.astype(str) + np.where(pd.to_datetime(R.day).dt.month <= 6, "H1", "H2")
    R["su"] = R[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1) == 2
    R["px"] = R[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1) == 1
    T = [f"PNSN su <= 20 km on usable pair days 2018-25: {R.id.nunique()} events"]
    for ns in STA:
        g = R[R.station == ns]
        T.append(f"\n{ns}: own su vote by half-year, per input variant (px vote in brackets)")
        V = g.pivot_table(index="h", columns="variant", values=["su", "px"], aggfunc="mean")
        n = g[g.variant == "vel"].groupby("h").size()
        for h in V.index:
            T.append(f"  {h} n={n.get(h, 0):3d}  " + "  ".join(f"{v} {V.loc[h, ('su', v)]:.2f} ({V.loc[h, ('px', v)]:.2f})"
                                                              for v in ["vel", "hp2", "counts", "counts_hp2"]))
        b = g[g.variant == "vel"]
        T.append(f"{ns}: median band power (dB) by half-year: noise vel | noise counts | event vel   [1-2, 2-5, 5-10, 10-20 Hz]")
        for h, x in b.groupby("h"):
            f = lambda k: " ".join(f"{x[f'{k}_{lo}-{hi}'].median():6.1f}" for lo, hi in BANDS)
            T.append(f"  {h}: {f('vel_noise')} | {f('cnt_noise')} | {f('vel_event')}")
    txt = os.path.join(HERE, "..", "..", "data", "trends", "lo2_lowfreq.txt")
    open(txt, "w").write("\n".join(T) + "\n")
    print("\n".join(T))


def report_classes():
    """Does the 2 Hz high-pass keep each analyst class recognisable? Own vote = analyst class, per station, era and
    input variant, for PNSN su (<= 20 km), eq (<= 20 km) and px (any distance), stations that took part in the event."""
    st = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st = st.set_index("v2_" + st.event_id.astype(str)).stations.fillna("")
    T, out = ["share of the station's own v13 vote that matches the analyst class (n events), 2018-21 | 2022-25"], {}
    for c, d in [("su", OUT), ("eq", os.path.join(OUT, "eq")), ("px", os.path.join(OUT, "px"))]:
        R = pd.read_csv(os.path.join(d, "rows.csv"))
        R = R[(R.model == "v13") & [s in st.get(i, "") for i, s in zip(R.id, R.station)]]
        R["vote"] = np.array(["eq", "px", "su"])[R[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1)]
        R["era"] = np.where(pd.to_datetime(R.day).dt.year <= 2021, "2018-21", "2022-25")
        T.append(f"\nanalyst {c}:")
        for ns in STA:
            for v in ["vel", "hp2", "counts", "counts_hp2"]:
                g = R[(R.station == ns) & (R.variant == v)]
                s = {e: (round(float((h.vote == c).mean()), 3), len(h)) for e, h in g.groupby("era")}
                mix = g.vote.value_counts(normalize=True).round(2).to_dict()
                out[f"{c} {ns} {v}"] = dict(by_era=s, votes=mix)
                T.append(f"  {ns} {v:10s} " + " | ".join(f"{x[0]:.2f} ({x[1]})" for x in s.values()) + f"   all votes {mix}")
    txt = os.path.join(HERE, "..", "..", "data", "trends", "lo2_highpass_check.txt")
    open(txt, "w").write("\n".join(T) + "\n")
    import json
    json.dump(out, open(txt.replace(".txt", ".json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--report", action="store_true"); a.add_argument("--classes", action="store_true")
    a.add_argument("--etype", default="su"); a.add_argument("--maxdist", type=float, default=20.0); a.add_argument("--n", type=int, default=0)
    a = a.parse_args()
    report() if a.report else report_classes() if a.classes else run(a.etype, a.maxdist, a.n)
