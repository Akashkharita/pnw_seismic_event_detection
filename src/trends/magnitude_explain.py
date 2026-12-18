"""Data for the "how the magnitude is computed" section of the trends page (dashboard/trends): one worked example and
the pieces of sizes.py behind every event's M.

  (1) example: one well-recorded su (2015-09-16, PNSN 61066332): per station the Z 1-20 Hz velocity trace (as
      event_net.qxn_event measures amp), its peak, SNR, station term and corrected amplitude, and the event's S and M;
  (2) station terms per quarter for the anchors and the stations with known gain changes;
  (3) calibration: S against PNSN M for the matched PNSN earthquakes, binned medians, the L1 cost against the slope b
      over a wider range than sizes.py searched (0.5-1.5), the residual against distance from the summit, and the same
      fit on the earthquakes within 20 km of the summit only (where nearly all our events are);
  (4) S distribution per class with the M scale.

  ~/miniconda3/envs/surface/bin/python src/trends/magnitude_explain.py
Out: data/trends/magnitude.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from sizes import SNR_USE, ANCHOR
from old_trend import TR

EX_ID, EX_DAY = "v2_423459", "2015-09-16"
TERM_STA = ANCHOR + ["UW.RCS", "UW.STAR", "UW.RVC", "UW.RER", "UW.RCM"]
SUMMIT = (46.85194, -121.76009)
NEAR = 20                                  # km from the summit: the near-summit calibration
km = lambda lat, lon: np.hypot((np.asarray(lon) - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])), (np.asarray(lat) - SUMMIT[0]) * 110.57)


def example(terms, sta, cal, near):
    import scipy.signal as ss
    from obspy import UTCDateTime
    import relabel_stream as RS
    from event_net import PRE, FS
    ev = pd.read_csv(f"/data/wsd01/ak287/relabel/days/{EX_DAY}/events.csv").set_index("id").loc[EX_ID]
    t = RS.utc(ev.tref)
    q = pd.read_csv(f"/data/wsd01/ak287/relabel/days/{EX_DAY}/qxn.csv")
    q = q[(q.id == EX_ID) & (q.model == "v13")]
    loc = pd.read_csv(f"/data/wsd01/ak287/locate/days/{EX_DAY}/locations.csv").set_index("id").loc[EX_ID]
    meth = next(m for m in ["a4", "env_onset", "enveloc"] if loc[f"{m}_lat"] == loc[f"{m}_lat"])
    elat, elon = loc[f"{meth}_lat"], loc[f"{meth}_lon"]
    un = pd.read_csv(f"/data/wsd01/ak287/locate/days/{EX_DAY}/uncert.csv").set_index("id").loc[EX_ID]
    k90 = pd.read_csv("/data/wsd01/ak287/locate/uncert/calibration.csv").set_index(["method", "cls"]).k90[(meth, "su")]
    pn = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False).query("evid == '61066332'").iloc[0]
    qt = str(pd.Timestamp(ev.tref).to_period("Q"))
    SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
    rows = []
    for r in q.itertuples():
        raw = RS.read_station(r.station, EX_DAY)
        s = RS.station_arrays(RS.window(raw, t - PRE - 20, t + 170 + 20), t)
        if s is None:
            continue
        vz = ss.sosfiltfilt(SOS, s[1][2].astype(np.float64) * s[2])
        w = vz[(PRE - 30) * FS:(PRE + 70) * FS]                                      # tref-30 .. +70 s
        b = w[: len(w) // 10 * 10].reshape(-1, 10)                                   # 5 Hz min / max pairs for drawing
        st = sta.loc[r.station]
        c = terms.get((r.station, qt))
        la = float(np.log10(r.amp))
        rows.append(dict(ns=r.station, lat=float(st.lat), lon=float(st.lon), d_ev=round(float(np.hypot((st.lon - elon) * 111.32 * np.cos(np.radians(elat)), (st.lat - elat) * 110.57)), 1),
                         amp=float(r.amp), la=round(la, 3), snr=float(r.snr_db), c=None if c is None else round(float(c), 3),
                         corr=None if c is None else round(la - c, 3), used=bool(r.snr_db >= SNR_USE and c is not None),
                         tmin=np.round(b.min(1) * 1e9, 1).tolist(), tmax=np.round(b.max(1) * 1e9, 1).tolist()))
    rows.sort(key=lambda x: x["d_ev"])
    S = float(np.median([x["corr"] for x in rows if x["used"]]))
    return dict(id=EX_ID, tref=str(ev.tref)[:19], pnsn="61066332", lat=float(elat), lon=float(elon), r_summit=round(float(km(elat, elon)), 1),
                loc_method=meth, loc_n_sta=int(loc[f"{meth}_n_sta"]), u90=round(float(un[f"{meth}_u90_km"]), 1), k90=round(float(k90), 2),
                pnsn_lat=float(pn.lat), pnsn_lon=float(pn.lon), pnsn_r_summit=round(float(km(pn.lat, pn.lon)), 1),
                d_pnsn=round(float(np.hypot((pn.lon - elon) * 111.32 * np.cos(np.radians(elat)), (pn.lat - elat) * 110.57)), 1),
                quarter=qt, S=round(S, 3), M=round(cal["a"] + cal["b"] * S, 2), M_near=round(near["a"] + near["b"] * S, 2), t0=-30, dt=0.2, unit="nm/s", stations=rows,
                raw_median=round(float(np.median([x["la"] for x in rows if x["used"]])), 3))


def main():
    sz = json.load(open(os.path.join(TR, "sizes_summary.json")))
    T = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
    terms = {(r.station, r.quarter): r.c for r in T.itertuples()}
    sta = pd.read_csv(os.path.join(TR, "stations.csv")).assign(ns=lambda d: d.net + "." + d.sta).set_index("ns")
    E = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet")
    out = dict(a=sz["a"], b=sz["b"])

    # (3) calibration
    m = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    m = m[(m.cls == "eq") & m.cat_id.notna() & m.mag.between(-1, 5)].drop(columns=["label", "t"]).merge(E, left_on="cat_id", right_on="id")
    m["r"] = km(m.lat, m.lon)
    bs = np.round(np.arange(0.2, 1.61, 0.01), 2)
    cost = [float(np.abs(m.mag - b * m.S - np.median(m.mag - b * m.S)).mean()) for b in bs]
    b_free = float(bs[int(np.argmin(cost))]); a_free = float(np.median(m.mag - b_free * m.S))
    m["res"] = m.mag - (sz["a"] + sz["b"] * m.S)
    nr = m[m.r < NEAR]                                           # the same L1 fit on earthquakes near the summit only
    cn = [float(np.abs(nr.mag - b * nr.S - np.median(nr.mag - b * nr.S)).mean()) for b in bs]
    b_near = float(bs[int(np.argmin(cn))]); a_near = float(np.median(nr.mag - b_near * nr.S))
    near = dict(a=round(a_near, 2), b=b_near, n=len(nr), mad=round(float(np.median(np.abs(nr.mag - a_near - b_near * nr.S))), 2),
                mad_global=round(float(np.median(np.abs(nr.res))), 2), cost=[round(x, 4) for x in cn],
                cut_M={k: round(a_near + b_near * float(k), 2) for k in ["-6.85", "-6.6", "-6.35"]})
    sb = np.arange(-7.6, -4.4, 0.2)
    binned = []
    for lo in sb:
        g = m[(m.S >= lo) & (m.S < lo + 0.2)]
        if len(g) >= 20:
            binned.append(dict(S=round(lo + 0.1, 2), n=len(g), M50=round(float(g.mag.median()), 2),
                               M16=round(float(g.mag.quantile(0.16)), 2), M84=round(float(g.mag.quantile(0.84)), 2)))
    rb = []
    for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 20), (20, 30), (30, 60), (60, 200)]:
        g = m[(m.r >= lo) & (m.r < hi)]
        if len(g) >= 20:
            rb.append(dict(r=f"{lo}-{hi}", n=len(g), res50=round(float(g.res.median()), 2), res16=round(float(g.res.quantile(0.16)), 2), res84=round(float(g.res.quantile(0.84)), 2)))
    smp = m.sample(min(4000, len(m)), random_state=0)
    out["cal"] = dict(n=len(m), S=smp.S.round(3).tolist(), M=smp.mag.round(2).tolist(), r=smp.r.round(1).tolist(), binned=binned,
                      cost=dict(b=bs.tolist(), c=[round(x, 4) for x in cost]), b_free=b_free, a_free=round(a_free, 2),
                      grid_lo=0.5, mad=round(float(np.median(np.abs(m.res))), 2), by_r=rb,
                      share_near=round(float((m.r < NEAR).mean()), 2), near=near, cut_M=sz["cut_M"])

    # (1) example
    out["example"] = example(terms, sta, sz, near)

    # (2) station terms per quarter
    qs = sorted(T.quarter.unique())
    out["terms"] = dict(quarters=qs, sta={s: [None if (s, q) not in terms else round(float(terms[(s, q)]), 3) for q in qs] for s in TERM_STA},
                        anchors=ANCHOR)

    # (4) S distribution per class
    edges = np.round(np.arange(-8.0, -4.0, 0.05), 2)
    out["hist"] = dict(edges=edges.tolist(), **{c: np.histogram(E.S[E.label == c], edges)[0].tolist() for c in ["su", "eq"]},
                       n={c: int((E.label == c).sum()) for c in ["su", "eq"]})
    json.dump(out, open(os.path.join(TR, "magnitude.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    ex = out["example"]
    print("example", ex["id"], "S", ex["S"], "M", ex["M"], "raw median", ex["raw_median"], "r_summit", ex["r_summit"])
    for s in ex["stations"]:
        print(f"  {s['ns']:9s} d {s['d_ev']:5.1f} la {s['la']:.2f} snr {s['snr']:5.1f} c {s['c']} corr {s['corr']} used {s['used']} peak_drawn {max(max(s['tmax']), -min(s['tmin'])):.0f} nm/s amp {s['amp']*1e9:.0f}")
    print("b in [0.2,1.6]:", b_free, a_free, "; sizes.py b:", sz["b"], "; near:", near["a"], near["b"], near["mad"], near["mad_global"], near["cut_M"], "example M_near", ex["M_near"])
    print(pd.DataFrame(rb).to_string(index=False))


if __name__ == "__main__":
    main()
