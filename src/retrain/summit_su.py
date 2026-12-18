"""Curated summit su training set (step 1 of the summit-px fix, see pick_analyse.py): v3 catalog events located
<= 5 km from the summit, both the ones v3 called px and the ones it called su, labelled su by physics, not by a model.

Stages (same envs as pick_summit.py, which supplies fetch and pick):
    ~/miniconda3/envs/amploc/bin/python src/retrain/summit_su.py sample --out /data/wsd01/ak287/summit_su
    ~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out /data/wsd01/ak287/summit_su --procs 16
    PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out ...
    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su.py feats --out ...
    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su.py label --out ...

sample: events.csv, up to --n per v3 class (px, su) spread evenly over 2010-2022, every station within NEAR_KM of the
        summit (column sta, ";"-joined). Left out: the summit gate weeks, the pick_summit test sample, and events within
        EQ_TOL_S of a PNSN earthquake within EQ_KM (PNWML comcat).
feats:  feats.csv, one row per event-station: Z onset and SNR (su_features.detect_onset, 1-20 Hz sliding RMS) and the
        su_features physical features of Z from onset-20 to onset+80 s.
label:  per event, from picks.csv + feats.csv (thresholds below):
          eq_like  volpick S >= PTH at >= N_S stations, or surfcat E (earthquake P) >= PTH at >= N_E stations
                   (stations within NEAR_KM of the summit; on the pick_summit sample this catches 98.7% of the PNSN
                   summit earthquakes and drops 7-8% of v3 summit px / su)
          weak     fewer than MIN_AGREE stations with SNR >= SNR_MIN whose onsets agree within AGREE_S
          su       the rest
        curated.csv: one row per (su event, station in the agreeing group) = a training trace with its onset.
        report.txt: counts per v3 class and status, and durations against training su/px (px_diag train_feats.csv).
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
from pick_summit import STATIONS, km, SR, WIN_PRE

NEAR_KM, EQ_KM, EQ_TOL_S = 15, 30, 60
NEAR = [k for k, v in STATIONS.items() if km(v[0], v[1]) <= NEAR_KM]
GATE_WEEKS = [("2014-01-15", "2014-01-22"), ("2016-06-01", "2016-06-08"), ("2019-07-01", "2019-07-08")]
PTH, N_S, N_E = 0.5, 5, 2
SNR_MIN, MIN_AGREE, AGREE_S = 10.0, 3, 15.0
PRE, POST = 20, 80


def sample(n, seed=0):
    D = pd.read_pickle(os.path.join(ROOT, "data", "px_review", "D.pkl"))
    D = D[(D.dist_from_summit_km <= 5) & D.most_common_class.isin(["px", "su"])].copy()
    D["tref"] = pd.to_datetime(D.rounded_start, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
    D = D[D.tref.dt.year.between(2010, 2022)]
    for a, b in GATE_WEEKS:
        D = D[~D.tref.between(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC") + pd.Timedelta(1, "D"))]
    test = pd.read_csv("/data/wsd01/ak287/pick_summit/events.csv")
    D = D[~(D.most_common_class + "_" + D.event_id).isin(test.id)]
    c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                    usecols=["event_id", "source_origin_time", "source_latitude_deg", "source_longitude_deg", "source_type"]).drop_duplicates("event_id")
    c = c[(c.source_type == "earthquake") & (km(c.source_latitude_deg, c.source_longitude_deg) <= EQ_KM)]
    eq_t = np.sort(pd.to_datetime(c.source_origin_time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
    t = D.tref.astype("int64").to_numpy() / 1e9
    i = np.clip(np.searchsorted(eq_t, t), 1, len(eq_t) - 1)
    near_eq = np.minimum(np.abs(eq_t[i] - t), np.abs(eq_t[i - 1] - t)) <= EQ_TOL_S
    print(f"left out {near_eq.sum()} events near a PNSN earthquake", flush=True)
    D = D[~near_eq]
    sta = ";".join(NEAR)
    rows = []
    for cls in ["px", "su"]:
        x = D[D.most_common_class == cls]
        per_year = int(np.ceil(n / x.tref.dt.year.nunique()))
        x = x.groupby(x.tref.dt.year, group_keys=False).apply(lambda g: g.sample(min(len(g), per_year), random_state=seed))
        x = x.sample(min(n, len(x)), random_state=seed)
        for r in x.itertuples():
            rows.append(dict(id=f"{cls}_{r.event_id}", group=f"v3_{cls}", tref=str(r.tref), lat=r.enveloc_latitude,
                             lon=r.enveloc_longitude, n_sta_v3=r.num_stations, sta=sta))
    ev = pd.DataFrame(rows)
    print(ev.group.value_counts().to_dict(), flush=True)
    return ev


def feats_one(args):
    import obspy
    sys.path.insert(0, os.path.join(HERE, ".."))
    from su_features import extract_features, detect_onset, FEATURE_NAMES
    r, out = args
    p = os.path.join(out, "wave", f"{r['id']}.npz")
    if not os.path.exists(p):
        return []
    z = np.load(p)
    t0 = obspy.UTCDateTime(str(z["t0"]))
    tref = t0 + WIN_PRE
    rows = []
    for x, ns in zip(z["data"], z["stations"]):
        d = dict(id=r["id"], station=str(ns))
        tr = obspy.Trace(x[0].astype(np.float64), header=dict(sampling_rate=SR, starttime=t0))
        onset, snr = detect_onset(tr, tref, search_before=45, search_after=100)
        d["snr_db"] = snr
        if onset is not None:
            d["onset_rel"] = round(onset - tref, 2)
            d.update(extract_features(tr.slice(onset - PRE, onset + POST), pre_seconds=PRE))
        rows.append(d)
    return rows


def feats(out, procs):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    rows = []
    with Pool(procs) as p:
        for i, res in enumerate(p.imap_unordered(feats_one, [(r, out) for r in ev.to_dict("records")], chunksize=4)):
            rows += res
            if i % 500 == 0:
                print("feats", i, "/", len(ev), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "feats.csv"), index=False)


def agree_group(t, tol=AGREE_S):
    """Indices of the largest set of onsets within tol of one of them."""
    best = []
    for v in t:
        g = np.where(np.abs(t - v) <= tol)[0]
        if len(g) > len(best):
            best = g
    return best


def label(out):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    pk = pd.read_csv(os.path.join(out, "picks.csv"))
    ft = pd.read_csv(os.path.join(out, "feats.csv"))
    win = lambda c: pk[c].where(pk[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), 0.0)   # pick window as pick_analyse.py
    pk["vP"], pk["vS"], pk["aE"] = win("volpick_P"), win("volpick_S"), win("a4_E")
    st = pd.DataFrame(STATIONS, index=["sla", "slo", "sel"]).T
    m = ft.merge(pk[["id", "station", "vP", "vS", "aE", "has_en"]], on=["id", "station"], how="left").merge(ev[["id", "group", "lat", "lon", "tref"]], on="id")
    m = m.join(st, on="station")
    m["dist"] = km(m.sla, m.slo, m.lat, m.lon)
    status, cur = {}, []
    for i, x in m.groupby("id"):
        x = x[x.station.isin(NEAR)]
        ps = ((x.vP >= 0.3) & (x.vS >= 0.3)).mean() if len(x) else 0.0
        if (x.vS >= PTH).sum() >= N_S or (x.aE >= PTH).sum() >= N_E:
            status[i] = ("eq_like", ps, 0, np.nan)
            continue
        good = x[(x.snr_db >= SNR_MIN) & x.onset_rel.notna()]
        g = good.iloc[agree_group(good.onset_rel.to_numpy())] if len(good) else good
        if len(g) < MIN_AGREE:
            status[i] = ("weak", ps, len(g), np.nan)
            continue
        status[i] = ("su", ps, len(g), g.duration_s.median())
        cur.append(g)
    s = pd.DataFrame.from_dict(status, orient="index", columns=["status", "ps_share", "n_agree", "dur_med"]).rename_axis("id").reset_index()
    ev = ev.drop(columns="sta").merge(s, on="id", how="left")
    ev.to_csv(os.path.join(out, "events_labelled.csv"), index=False)
    cur = pd.concat(cur)
    cur["onset"] = [str(pd.Timestamp(t) + pd.Timedelta(o, "s")) for t, o in zip(cur.tref, cur.onset_rel)]
    cur[["id", "group", "station", "onset", "onset_rel", "snr_db", "dist", "has_en", "duration_s", "peak_freq_hz",
         "spec_centroid_hz", "band_ratio_1_3", "band_ratio_3_6"]].to_csv(os.path.join(out, "curated.csv"), index=False)

    L = [f"thresholds: PTH {PTH}, N_S {N_S}, N_E {N_E}, SNR_MIN {SNR_MIN} dB, MIN_AGREE {MIN_AGREE}, AGREE_S {AGREE_S} s"]
    L.append("\n== events by v3 class and status\n" + ev.groupby(["group", "status"]).size().unstack(fill_value=0).to_string())
    L.append(f"\n== curated traces: {len(cur)} from {cur.id.nunique()} events; per v3 class:\n" + cur.groupby("group").agg(
        traces=("id", "size"), events=("id", "nunique")).to_string())
    L.append("\n== traces per station\n" + cur.station.value_counts().to_string())
    tf = pd.read_csv("/data/wsd01/ak287/px_diag/train_feats.csv")
    q = lambda s: f"median {s.median():5.1f}  IQR [{s.quantile(.25):5.1f}, {s.quantile(.75):5.1f}]  <8 s {(s < 8).mean():.2f}  n {s.notna().sum()}"
    L.append("\n== Z duration_s (curated: counts 100 Hz; training: velocity 50 Hz, px_diag)")
    for g, x in cur.groupby("group"):
        L.append(f"curated {g:7s} {q(x.duration_s)}")
    for c in ["su", "px"]:
        L.append(f"train   {c:7s} {q(tf[tf.cls == c].duration_s)}")
    L.append("\n== Z peak frequency (Hz)")
    for g, x in cur.groupby("group"):
        L.append(f"curated {g:7s} {q(x.peak_freq_hz)}")
    for c in ["su", "px"]:
        L.append(f"train   {c:7s} {q(tf[tf.cls == c].peak_freq_hz)}")
    open(os.path.join(out, "report.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "feats", "label"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "wave"), exist_ok=True)
    if a.stage == "sample":
        sample(a.n).to_csv(os.path.join(a.out, "events.csv"), index=False)
    elif a.stage == "feats":
        feats(a.out, a.procs)
    else:
        label(a.out)


if __name__ == "__main__":
    main()
