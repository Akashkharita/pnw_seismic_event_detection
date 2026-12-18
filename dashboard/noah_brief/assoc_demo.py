"""Association worked example for the Noah brief: 40 minutes of real station detections (28 Jul 2020) run through
associate_catalog.py step by step, exactly as catalog_v3 was built (same detections, same rules, same envelopes).
Writes assoc.json, read by build.py.
Run (amploc env, the detection cache is a numpy-2 pickle):
  ~/miniconda3/envs/amploc/bin/python dashboard/noah_brief/assoc_demo.py
"""
import os, sys, json
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "../../src"))
import associate_catalog as A

V3 = "/data/wsd01/ak287/catalog_v3"
DET_CSV = os.path.join(H, "../../data/detection_gpu/2020")
DAY = "20200728"
LO, HI = pd.Timestamp("2020-07-28 11:28", tz="UTC").timestamp(), pd.Timestamp("2020-07-28 12:10", tz="UTC").timestamp()
S16 = "UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR".split()
ENV_DT = 2                                       # seconds per envelope sample on the page


def main():
    d = pd.read_pickle(f"{V3}/catalog/dets_2020.pkl")
    t0 = pd.Timestamp("2020-07-28", tz="UTC").timestamp()
    day = d[(d.tp >= t0 - 3600) & (d.tp < t0 + 86400 + 3600)].copy()
    a = A.assoc(day)                                                     # step 1: anchor windows on peak times
    raw_cid = a.cid.copy()
    a2, M, nq, nc = A.merge(a, f"{V3}/env", 4)                          # step 2: merge + energy check
    E, v = A.events(a2)                                                  # steps 3-4: one vote, >= 3 stations, label
    # check against the production association
    C = pd.read_csv(f"{V3}/catalog/events.csv"); C["t"] = pd.to_datetime(C.t, format="ISO8601", utc=True)
    c = C[(C.t >= pd.Timestamp(LO, unit="s", tz="UTC")) & (C.t < pd.Timestamp(HI, unit="s", tz="UTC"))]
    e = E[(E.t >= pd.Timestamp(LO, unit="s", tz="UTC")) & (E.t < pd.Timestamp(HI, unit="s", tz="UTC"))]
    print("replicated", e[["t", "n_sta", "label"]].astype(str).values.tolist())
    print("catalog   ", c[["t", "n_sta", "label"]].astype(str).values.tolist())
    assert len(e) == len(c) and (e.n_sta.values == c.n_sta.values).all() and (e.label.values == c.label.values).all()

    # end times from the detection files (the cache keeps start and peak only)
    ends = []
    for s in S16:
        f = os.path.join(DET_CSV, f"{s}_{DAY}_0000_{DAY}_2359_events.csv")
        if os.path.exists(f):
            x = pd.read_csv(f)
            ends.append(pd.DataFrame(dict(sta=s, cls=x["class"], tp=pd.to_datetime(x.peak_time, utc=True).astype("int64") / 1e9,
                                          te=pd.to_datetime(x.end_time, utc=True).astype("int64") / 1e9)))
    ends = pd.concat(ends)
    a2 = a2.assign(raw=raw_cid.values)
    s = a2[(a2.tp >= LO) & (a2.tp < HI)].merge(ends, on=["sta", "cls", "tp"], how="left")
    vote = A.one_vote(a2)
    s["vote"] = s.set_index(["cid", "sta", "cls", "tp"]).index.isin(vote.set_index(["cid", "sta", "cls", "tp"]).index)
    vv = v.set_index(["cid", "sta", "cls", "tp"])
    s["event"] = [int(vv.event_id.get((r.cid, r.sta, r.cls, r.tp), -1)) for r in s.itertuples()]
    s["w"] = np.clip(np.log10(np.maximum(s.snr.fillna(3).values, 1)), 0, 1)
    nst = vote.groupby("cid").sta.nunique()
    groups = []
    for cid, g in s.groupby("cid"):
        raws = sorted(g.raw.unique())
        groups.append(dict(cid=int(cid), raw=[int(x) for x in raws], n_sta=int(nst.get(cid, 0)),
                           lo=float(g.tp.min()), hi=float(g.tp.max()), anchor=float(a2[a2.raw == raws[0]].tp.min())))
    ev = [dict(id=int(r.event_id), cid=int(r.cid), t=r.t.timestamp(), t_first=r.t_first.timestamp(), t_last=r.t_last.timestamp(),
               n_sta=int(r.n_sta), s=dict(eq=r.s_eq, px=r.s_px, su=r.s_su), label=r.label, score=round(float(r.score), 3))
          for r in e.itertuples()]
    mg = M[M.cid_from.isin(s.raw) | M.cid_to.isin(s.raw)] if len(M) else M
    # envelopes: 1 s RMS (log10 mean square) -> dB above the station's median over the span, max per ENV_DT
    sta_xy = {x["id"]: x for x in json.load(open(os.path.join(H, "../helicorder/data/meta.json")))["stations"]}
    rows = []
    for st in S16:
        f = f"{V3}/env/2020/{st}_{DAY}.npz"
        env = None
        if os.path.exists(f):
            z = np.load(f); e0 = float(z["e0"]); lms = z["lms"].astype(np.float64)
            i0, i1 = int(LO - e0), int(HI - e0)
            seg = 10 * lms[i0:i1]                                    # dB (mean square)
            seg = seg[: len(seg) // ENV_DT * ENV_DT].reshape(-1, ENV_DT).max(1)
            env = np.clip(np.round(seg - np.nanmedian(seg)), 0, 40)
            env = [int(x) if np.isfinite(x) else -1 for x in env]
        rows.append(dict(id=st, d=sta_xy[st]["d_summit"] if st in sta_xy else None, env=env))
    rows.sort(key=lambda r: r["d"] if r["d"] is not None else 99)
    F = pd.read_csv(f"{V3}/catalog_v3.csv"); F["ts"] = pd.to_datetime(F.onset_utc, format="ISO8601", utc=True).astype("int64") / 1e9
    F = F[(F.ts >= LO) & (F.ts < HI)]
    P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv"); P["ts"] = pd.to_datetime(P.t, format="mixed", utc=True).astype("int64") / 1e9
    P = P[(P.ts >= LO) & (P.ts < HI)]
    out = dict(lo=LO, hi=HI, env_dt=ENV_DT, stations=rows,
               dets=[dict(sta=r.sta, cls=r.cls, ts=r.ts, tp=r.tp, te=None if pd.isna(r.te) else r.te, mx=round(r.mx, 3),
                          snr=None if pd.isna(r.snr) else round(r.snr, 2), w=round(r.w, 3), raw=int(r.raw), cid=int(r.cid),
                          vote=bool(r.vote), event=r.event) for r in s.itertuples()],
               groups=groups, events=ev,
               merges=[dict(a=int(r.cid_from), b=int(r.cid_to), dt=round(float(r.dt), 1)) for r in mg.itertuples()],
               final=[dict(t=r.ts, tier=r.tier, label=r.label, p_su=r.p_su, p_eq=r.p_eq, p_px=r.p_px, n_sta=int(r.n_sta), M=r.M) for r in F.itertuples()],
               pnsn=[dict(t=r.ts, evid=r.evid, type=r.etype) for r in P.itertuples()])
    out["prob"] = prob_curves(out["dets"])
    json.dump(out, open(os.path.join(H, "assoc.json"), "w"), separators=(",", ":"))
    print(f"{len(s)} detections, {len(groups)} groups, {len(ev)} events, merges {len(out['merges'])}, final {len(F)}, pnsn {len(P)}")
    print("ASSOC_DONE")


def prob_curves(dets):
    """Smoothed stage-1 probabilities (eq, px, su) of every station over the span, from the saved *_probs.npz of the
    detection run, plus a check that re-running the entry/exit/peak rule on them gives the catalog's detections."""
    from detect import smooth_moving_avg
    CLASSES = ["eq", "px", "no", "su"]

    def detect_with_peak(x, enter_thr=0.15, exit_thr=0.15, peak_thr=0.5):     # daily_detection_gpu.detect_with_peak (no torch here)
        out, inside = [], False
        for i, v in enumerate(x):
            if not inside and v >= enter_thr:
                st, mx, mi, inside = i, v, i, True
            elif inside:
                if v > mx:
                    mx, mi = v, i
                if v < exit_thr:
                    if mx >= peak_thr:
                        out.append((st, i, mi, mx, None, None))
                    inside = False
        if inside and mx >= peak_thr:
            out.append((st, len(x) - 1, mi, mx, None, None))
        return out
    out, n_ok, n_all = {}, 0, 0
    for st in S16:
        f = os.path.join(DET_CSV, f"{st}_{DAY}_0000_{DAY}_2359_probs.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f); segs = []
        for k in sorted({int(x[1:]) for x in z.files if x.startswith("p")}):
            P = z[f"p{k}"].astype(np.float64); tc0 = pd.Timestamp(str(z[f"t{k}"]), tz="UTC").timestamp() if pd.Timestamp(str(z[f"t{k}"])).tzinfo is None else pd.Timestamp(str(z[f"t{k}"])).timestamp()
            S = {c: smooth_moving_avg(P[:, CLASSES.index(c)]) for c in ("eq", "px", "su")}
            t = tc0 + 10.0 * np.arange(len(P))
            for c in ("eq", "px", "su"):                        # the rule, re-run
                for si, ei, pi, mx, _, _ in detect_with_peak(S[c]):
                    if LO <= t[pi] < HI:
                        n_all += 1
                        m = [d for d in dets if d["sta"] == st and d["cls"] == c and abs(d["tp"] - t[pi]) < 1]
                        n_ok += bool(m) and abs(m[0]["ts"] - t[si]) < 1 and abs((m[0]["te"] or 0) - t[ei]) < 1
            keep = (t >= LO - 60) & (t < HI + 60)
            if keep.any():
                segs.append(dict(t0=float(t[keep][0]), **{c: np.round(S[c][keep], 3).tolist() for c in ("eq", "px", "su")}))
        out[st] = segs
    print(f"rule re-run on saved probabilities: {n_ok}/{n_all} detections reproduced (start, end, peak); catalog has {len(dets)}")
    return out


if __name__ == "__main__":
    main()
