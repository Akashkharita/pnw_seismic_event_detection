"""Example waveforms for the "Checks before deploying" chapter of the progress report (dashboard/association): one
event per check outcome, as the event-level classifier sees it.

  summit eq kept       PNSN eq within 5 km of the summit, leave-one-year-out (LOYO) prediction eq
  summit eq -> su      the same, prediction su (the shallow ones)
  summit su kept       PNSN su within 5 km of the summit (catalog location), prediction su
  blast kept           PNSN px, strong (>= 8 stations above 10 dB), prediction px
  blast -> su          PNSN px, weak or mid (<= 7), prediction su
  test B -> eq         test B summit event (no label), the 2010-20 model calls it eq

Each is the event closest to its group's median strength (n_snr10). Per station: Z ground velocity, 1-20 Hz (the
band QuakeXNet filters to), from tref-40 to +110 s, min/max-decimated for drawing, with its peak velocity, SNR,
QuakeXNet v13 probabilities and the picks used as features (volpick P/S, a4 E).

Run with the surface env from the repo root:
    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/export_waveforms.py
        -> dashboard/association/data/waveforms.json
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, scipy.signal as ss
from event_net import event_feats, PRE, FS
from pick_summit import STATIONS, km, WIN_PRE
from sklearn.ensemble import HistGradientBoostingClassifier

EN, ES = "/data/wsd01/ak287/event_net", "/data/wsd01/ak287/event_net_summit"
OUT = "dashboard/association/data/waveforms.json"
CL = ["eq", "px", "su"]
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]; PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
T0, T1, NPT = -40, 110, 1500                         # s around tref; drawn points per trace (min/max pairs)
SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")

f = event_feats(EN, "v13"); sm = event_feats(ES, "v13")
cols = [c for c in f if c.startswith("q_")] + AMP + PICK
fit = lambda tr: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
    tr[cols], tr.cls.map(CL.index), sample_weight=1 / tr.cls.map(tr.cls.value_counts()))
P = np.zeros((len(f), 3))
for yr in sorted(f.year.unique()):
    k = (f.year == yr).to_numpy()
    P[k] = fit(f[~k]).predict_proba(f.loc[k, cols])
f[["p_eq", "p_px", "p_su"]] = P; f["pred"] = np.array(CL)[P.argmax(1)]
sm[["p_eq", "p_px", "p_su"]] = fit(f[f.split == "train"]).predict_proba(sm[cols]); sm["pred"] = np.array(CL)[sm[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1)]

# distance from the summit: ComCat location for eq/px, our catalog location (amploc, matched in time) for su
c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                usecols=["event_id", "source_latitude_deg", "source_longitude_deg", "source_depth_km"]).drop_duplicates("event_id")
c["d_km"] = km(c.source_latitude_deg, c.source_longitude_deg)
f["eid"] = f.id.str.split("_", n=1).str[1]
f = f.merge(c[["event_id", "d_km", "source_depth_km"]], left_on="eid", right_on="event_id", how="left")
f["tref"] = pd.to_datetime(f.tref, utc=True, format="ISO8601")
D = pd.read_csv(os.path.join(EN, "D_loc.csv"))
D["t"] = pd.to_datetime(D.rounded_start, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
su = f[f.cls == "su"][["tref"]].reset_index().sort_values("tref")
m = pd.merge_asof(su, D.sort_values("t")[["t", "dist_from_summit_km"]], left_on="tref", right_on="t", direction="nearest",
                  tolerance=pd.Timedelta(60, "s"))
f.loc[m["index"], "d_km"] = m.dist_from_summit_km.to_numpy()
pn = f[f.source == "pnsn"]

GROUPS = [
    ("eq_eq", "Summit earthquake, kept as eq", "PNSN analyst eq within 5 km of the summit", pn[(pn.cls == "eq") & (pn.d_km <= 5) & (pn.pred == "eq")], EN),
    ("eq_su", "Summit earthquake, called su", "PNSN analyst eq within 5 km of the summit, shallow (depth < 0 km)", pn[(pn.cls == "eq") & (pn.d_km <= 5) & (pn.pred == "su") & (pn.source_depth_km < 0)], EN),
    ("su_su", "Summit surface event, kept as su", "PNSN analyst su within 5 km of the summit", pn[(pn.cls == "su") & (pn.d_km <= 5) & (pn.pred == "su")], EN),
    ("px_px", "Strong blast, kept as px", "PNSN analyst px, ≥ 8 stations above 10 dB", pn[(pn.cls == "px") & (pn.n_snr10 >= 8) & (pn.pred == "px")], EN),
    ("px_su", "Weak blast, called su", "PNSN analyst px, ≤ 7 stations above 10 dB", pn[(pn.cls == "px") & (pn.n_snr10 <= 7) & (pn.pred == "su")], EN),
    ("b_eq", "Test B summit event, called eq", "Random catalog event within 5 km of the summit, no analyst label", sm[sm.in_random.astype(bool) & (sm.pred == "eq")], ES),
]

q = {d: pd.read_csv(os.path.join(d, "qxn.csv")).query("model == 'v13'").set_index(["id", "station"]) for d in (EN, ES)}
pk = {d: pd.read_csv(os.path.join(d, "picks.csv")).set_index(["id", "station"]) for d in (EN, ES)}


def pick_t(r, c, th):
    """Pick time in s after tref, if the pick counts as a feature (event_feats window and threshold)."""
    t = r[c + "_t"]
    return round(float(t - WIN_PRE), 2) if r[c] >= th and WIN_PRE - 20 <= t <= WIN_PRE + 40 else None


def trace(v):
    """Min/max pairs over NPT bins: keeps the peaks a plain decimation would drop."""
    b = v[:len(v) // NPT * NPT].reshape(NPT, -1)
    return np.stack([b.min(1), b.max(1)], 1).ravel()


out = []
for key, title, what, g, d in GROUPS:
    r = g.iloc[(g.n_snr10 - g.n_snr10.median()).abs().argsort(kind="stable").iloc[0]]
    z = np.load(os.path.join(d, "wave", f"{r.id}.npz"))
    v = z["vel"][:, 2].astype(np.float64) * z["amp"][:, None]
    v = ss.sosfiltfilt(SOS, v, axis=-1)[:, (PRE + T0) * FS:(PRE + T1) * FS]
    sta = []
    for i, ns in enumerate(z["stations"]):
        if not np.abs(v[i]).max() > 0 or (r.id, ns) not in q[d].index:
            continue
        qq, pp = q[d].loc[(r.id, ns)], pk[d].loc[(r.id, ns)] if (r.id, ns) in pk[d].index else None
        la, lo, _ = STATIONS[ns]
        sta.append(dict(sta=ns.split(".")[1], d=round(float(km(la, lo)), 1), peak=float(np.abs(v[i]).max()),
                        snr=float(qq.snr_db), q={c_: round(float(qq[f"p_{c_}"]), 3) for c_ in CL + ["no"]},
                        P=pick_t(pp, "volpick_P", 0.3) if pp is not None else None,
                        S=pick_t(pp, "volpick_S", 0.3) if pp is not None else None,
                        E=pick_t(pp, "a4_E", 0.5) if pp is not None else None,
                        w=[round(float(x), 3) for x in trace(v[i] / np.abs(v[i]).max())]))
    sta.sort(key=lambda s: s["d"])
    out.append(dict(key=key, title=title, what=what, n_group=len(g), id=r.id, tref=str(r.tref)[:19], label=r.cls,
                    pred=r.pred, prob={c_: round(float(r[f"p_{c_}"]), 3) for c_ in CL},
                    d_km=None if "d_km" not in r or pd.isna(r.d_km) else round(float(r.d_km), 1),
                    depth=None if "source_depth_km" not in r or pd.isna(r.source_depth_km) else round(float(r.source_depth_km), 1),
                    feats={k: (None if pd.isna(r[k]) else round(float(r[k]), 3)) for k in ["n_snr10", "n_det", "top_d_summit", "amp_decay", "nS", "nE", "nP", "sp_med"]},
                    t0=T0, t1=T1, stations=sta))
    print(key, len(g), r.id, r.tref, r.cls, "->", r.pred, "n_snr10", r.n_snr10, "stations", len(sta), flush=True)

json.dump(out, open(OUT, "w"), separators=(",", ":"))
print(OUT, os.path.getsize(OUT), "bytes")
