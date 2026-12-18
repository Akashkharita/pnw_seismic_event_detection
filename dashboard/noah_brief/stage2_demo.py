"""Stage-2 (event classifier) worked example for the Noah brief.

Refits the production stage-2 model exactly as relabel_stream.label() does for catalog_v3 (event_net v13 features from the
16 v3 stations, HistGradientBoosting, events before 2021), checks that it reproduces the catalog probabilities of the four
example events, and exports for each event: the per-station inputs (v13 probabilities, amplitude, SNR, picks), its 24
features, how the probability moves when each feature is set to a typical value, plus the training set for a scatter.
Writes stage2.json, read by build.py.
Run: OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python dashboard/noah_brief/stage2_demo.py
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "../../src/retrain"))
from sklearn.ensemble import HistGradientBoostingClassifier
from event_net import event_feats, BAD_SPANS
from pick_summit import STATIONS, km, WIN_PRE
from summit_su import NEAR, PTH

EN, RV3 = "/data/wsd01/ak287/event_net", "/data/wsd01/ak287/relabel_v3"
KEEP = set("UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR".split(","))
CL = ["eq", "px", "su"]
QX = [f"q_{c}_{k}" for k in ("mean", "vote", "top3") for c in CL]
PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
EX = [("su", 287550, "2020-07-28", "61663391"), ("eq", 307917, "2021-01-15", "uw61699007"), ("px", 226815, "2019-01-15", "uw61509296"), ("hard", 329236, "2021-07-24", "uw61749687")]
SCATTER = ["q_su_mean", "q_px_mean", "q_eq_mean", "nS", "nE", "nP", "sp_med", "top_d_summit", "amp_decay", "p_slowness"]


def stations_table(day, eid):
    """Per-station inputs of one event, filtered as event_feats does (16 stations, no bad spans)."""
    q = pd.read_csv(f"{day}/qxn.csv").query("model == 'v13' and id == @eid")
    q = q[q.station.isin(KEEP)]
    tref = pd.Timestamp(pd.read_csv(f"{day}/events.csv").set_index("id").tref[eid])
    for s, t0, t1 in BAD_SPANS:
        q = q[~((q.station == s) & (tref >= pd.Timestamp(t0, tz="UTC")) & (tref < pd.Timestamp(t1, tz="UTC")))]
    pk = pd.read_csv(f"{day}/picks.csv").query("id == @eid")
    for c in ["volpick_P", "volpick_S", "stead_P", "stead_S", "a4_P", "a4_E"]:
        pk[c + "w"] = pk[c].where(pk[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), 0.0)
    m = q.merge(pk, on=["id", "station"], how="left")
    m["la"] = m.station.map(lambda s: STATIONS[s][0]); m["lo"] = m.station.map(lambda s: STATIONS[s][1])
    m["d_summit"] = km(m.la, m.lo)
    ref = m.loc[m.amp.idxmax()]
    m["d_loud"] = km(m.la, m.lo, ref.la, ref.lo)
    m["det"] = ((1 - m.p_no) >= 0.5) & (m.snr_db >= 6)
    m["top3"] = m.index.isin(m.nlargest(3, "amp").index)
    m["near"] = m.station.isin(NEAR)
    rows = []
    for r in m.sort_values("d_summit").itertuples():
        f = lambda v: None if pd.isna(v) else round(float(v), 3)
        rows.append(dict(sta=r.station, d=round(r.d_summit, 1), d_loud=round(r.d_loud, 2), amp=float(r.amp), snr=f(r.snr_db),
                         p=[f(r.p_eq), f(r.p_px), f(r.p_no), f(r.p_su)], det=bool(r.det), top3=bool(r.top3), near=bool(r.near),
                         vP=f(r.volpick_Pw), vP_t=f(r.volpick_P_t - WIN_PRE) if r.volpick_Pw >= 0.3 else None,
                         vS=f(r.volpick_Sw), vS_t=f(r.volpick_S_t - WIN_PRE) if r.volpick_Sw >= 0.3 else None,
                         sP=f(r.stead_Pw), sS=f(r.stead_Sw), aP=f(r.a4_Pw), aE=f(r.a4_Ew)))
    return rows


def main():
    f = event_feats(EN, "v13", KEEP)
    cols = QX + AMP + PICK                                        # same set as relabel_stream.label()
    cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                     "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = f[f.split == "train"]; y = tr.cls.map(CL.index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    med = tr[cols].median()
    lab = pd.read_csv(f"{RV3}/labels.csv").set_index("event_id")
    cat = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv").set_index("event_id")
    out = []
    en = pd.read_csv(f"{EN}/events.csv")
    for key, eid, day, evid in EX:
        D = f"{RV3}/days/{day}"
        e = event_feats(D, "v13", KEEP)
        e = e[e.event_id == eid]
        p = clf.predict_proba(e[cols])[0]
        print(key, eid, "refit", np.round(p, 4), "labels.csv", lab.loc[eid, ["p_eq", "p_px", "p_su"]].values, "catalog", cat.loc[eid, ["p_eq", "p_px", "p_su"]].values)
        k = int(np.argmax(p))
        abl = []
        for c in cols:                                            # one feature at a time set to the training median
            x = e[cols].copy(); x[c] = med[c]
            abl.append(dict(f=c, dp=round(float(clf.predict_proba(x)[0][k] - p[k]), 4)))
        grp = {}
        for g, cc in [("QuakeXNet summary", QX), ("phase pickers", PICK), ("amplitudes", AMP)]:
            x = e[cols].copy(); x[cc] = med[cc].values
            grp[g] = [round(float(v), 4) for v in clf.predict_proba(x)[0]]
        val = {c: (None if pd.isna(v) else round(float(v), 3)) for c, v in e[cols].iloc[0].items()}
        out.append(dict(key=key, event_id=eid, id=e.id.iloc[0], p=[round(float(v), 4) for v in p], label=CL[k], feats=val,
                        abl=abl, groups=grp, stations=stations_table(D, e.id.iloc[0]),
                        split=(en[en.id.str.endswith("_" + evid)].split.tolist() or ["not used"])[0]))
    # training distributions per class (quartiles) for the fingerprint, and points for the scatter
    q = {c: {k: [None if pd.isna(v) else round(float(v), 3) for v in tr[tr.cls == k][c].quantile([.1, .25, .5, .75, .9])] for k in CL} for c in cols}
    pts = tr[["cls"] + SCATTER].copy()
    pts = dict(cls=pts.cls.tolist(), **{c: [None if pd.isna(v) else round(float(v), 3) for v in pts[c]] for c in SCATTER})
    json.dump(dict(examples=out, cols=cols, quant=q, train_n=tr.cls.value_counts().to_dict(), pts=pts),
              open(os.path.join(H, "stage2.json"), "w"), separators=(",", ":"))
    print("train", tr.groupby(["source", "cls"]).size().to_dict())
    print("STAGE2_DONE", os.path.getsize(os.path.join(H, "stage2.json")) / 1e6, "MB")


if __name__ == "__main__":
    main()
