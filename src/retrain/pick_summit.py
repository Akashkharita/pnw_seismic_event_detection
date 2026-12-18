"""How do phase pickers behave on summit "px" (v3 called px, located <= 5 km from the summit), summit su, and PNSN
earthquakes <= 5 km from the summit (known depths, the reference)? The P/S picks also give S-P times and a first
look at depth.

Three stages (D.pkl needs the amploc env, pnwstore lives in `surface`, the picker weights need seisbench >= 0.11):
    ~/miniconda3/envs/amploc/bin/python src/retrain/pick_summit.py sample --out /data/wsd01/ak287/pick_summit
    ~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out /data/wsd01/ak287/pick_summit
    PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out ...

sample_train: the same for training (PNWML) px / su / eq, one trace each at its own station (column sta), tref = analyst P:
    ~/miniconda3/envs/amploc/bin/python src/retrain/pick_summit.py sample_train --out /data/wsd01/ak287/pick_train

fetch: events.csv (sample) and wave/<id>.npz: raw counts, 100 Hz, ZNE (missing components zero), every station
       within 22 km of the summit that returns Z, WIN_PRE s before the reference time to WIN_POST after.
       Reference time: rounded_start + 40 s for su/px (catalog-event-time-offset), origin time for eq.
pick:  picks.csv, one row per event-station: surfcat su picker a4 (3-seed mean; P = su first arrival, E = earthquake
       P onset, the reject class) and PhaseNet stead and volpick (P, S): max probability and its time (s after the
       window start) per phase.
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
SUMMIT = (46.853, -121.760)
SR, WIN_PRE, WIN_POST = 100, 60, 120
STATIONS = {   # net.sta: (lat, lon, elev m), every UW/CC station within 22 km (IRIS, 2026-10-29)
    "CC.ARAT": (46.789, -121.853, 1822), "CC.COPP": (46.798, -121.8287, 1895), "CC.CRBN": (46.9882, -121.961, 500),
    "CC.GNOB": (46.7941, -121.9144, 1659), "CC.GOBB": (46.7941, -121.9144, 1659), "CC.GTWY": (46.7402, -121.917, 617),
    "CC.KAUT": (46.7303, -121.8574, 689), "CC.MILD": (46.8081, -121.7757, 2016), "CC.OBSR": (46.8997, -121.8153, 2382),
    "CC.OPCH": (46.7313, -121.5713, 593), "CC.PANH": (46.859, -121.6426, 2086), "CC.PARA": (46.7864, -121.7422, 1651),
    "CC.PR01": (46.9101, -122.0376, 648), "CC.PR03": (46.9034, -122.0327, 523), "CC.PR04": (46.9298, -121.9886, 908),
    "CC.PR05": (46.8417, -121.9489, 1553), "CC.RUSH": (46.9031, -121.9442, 1235), "CC.SIFT": (46.8668, -121.9533, 732),
    "CC.TABR": (46.8043, -121.8495, 1278), "CC.TAVI": (46.7957, -121.8842, 1055), "CC.VOIT": (46.9664, -121.9833, 977),
    "CC.WOW": (46.78, -121.8851, 875), "UW.FMW": (46.9419, -121.6715, 1897), "UW.LO2": (46.7506, -121.8096, 853),
    "UW.LON": (46.7506, -121.8096, 853), "UW.RCM": (46.8356, -121.7332, 3077), "UW.RCS": (46.8708, -121.7323, 2877),
    "UW.RER": (46.8186, -121.8425, 1751), "UW.RVC": (46.9441, -121.9742, 1000), "UW.STAR": (46.8508, -121.793, 3365),
}


def km(la, lo, la0=SUMMIT[0], lo0=SUMMIT[1]):
    return 111.2 * np.hypot(np.asarray(la) - la0, (np.asarray(lo) - lo0) * np.cos(np.radians(la0)))


def sample(n_ns, n_eq, seed=0):
    D = pd.read_pickle(os.path.join(ROOT, "data", "px_review", "D.pkl"))
    D = D[(D.dist_from_summit_km <= 5) & D.t.dt.year.between(2020, 2022)]
    rows = []
    for c in ["px", "su"]:
        x = D[D.most_common_class == c].sample(n_ns, random_state=seed)
        for r in x.itertuples():
            rows.append(dict(id=f"{c}_{r.event_id}", group=f"summit_{c}", tref=str(pd.Timestamp(r.rounded_start).tz_convert("UTC") + pd.Timedelta(40, "s")),
                             lat=r.enveloc_latitude, lon=r.enveloc_longitude, depth_km=np.nan, n_sta_v3=r.num_stations))
    c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                    usecols=["event_id", "source_origin_time", "source_latitude_deg", "source_longitude_deg",
                             "source_depth_km", "source_type", "preferred_source_magnitude"]).drop_duplicates("event_id")
    c = c[(c.source_type == "earthquake") & (km(c.source_latitude_deg, c.source_longitude_deg) <= 5)
          & c.source_origin_time.str[:4].astype(int).between(2020, 2022)].sample(n_eq, random_state=seed)
    for r in c.itertuples():
        rows.append(dict(id=f"eq_{r.event_id}", group="summit_eq", tref=r.source_origin_time, lat=r.source_latitude_deg,
                         lon=r.source_longitude_deg, depth_km=r.source_depth_km, mag=r.preferred_source_magnitude))
    return pd.DataFrame(rows)


def sample_train(n, n_eq, seed=0):
    """Training (PNWML) px / su / eq, one trace each, <= 2022; tref = analyst P onset, sta = the trace's station."""
    P = "/data/whd02/niyiyu_data/PNWML/"
    c = pd.read_csv(P + "comcat/metadata.csv", low_memory=False)
    e = pd.read_csv(P + "exotic/metadata.csv", low_memory=False)
    rows = []
    for df, cls, k in [(c[c.source_type == "explosion"], "px", n), (e[e.source_type == "surface event"], "su", n),
                       (c[c.source_type == "earthquake"], "eq", n_eq)]:
        df = df[df.trace_P_arrival_sample.notna() & (df.trace_snr_db.astype(str).str.split("|").str[-1].astype(float) > 1)]
        df = df[df.trace_start_time.str[:4].astype(int) <= 2022].sample(k, random_state=seed)
        for r in df.itertuples():
            t = pd.Timestamp(r.trace_start_time) + pd.Timedelta(r.trace_P_arrival_sample / r.trace_sampling_rate_hz, "s")
            d = dict(id=f"t{cls}_{r.event_id}_{r.station_code}", group=f"train_{cls}", tref=str(t.tz_localize("UTC") if t.tzinfo is None else t),
                     sta=f"{r.station_network_code}.{r.station_code}", cha=r.station_channel_code + "?", sp_true=(r.trace_S_arrival_sample - r.trace_P_arrival_sample) / r.trace_sampling_rate_hz)
            if cls != "su":
                d.update(lat=r.source_latitude_deg, lon=r.source_longitude_deg, depth_km=r.source_depth_km, mag=r.preferred_source_magnitude,
                         dist_km=float(km(r.station_latitude_deg, r.station_longitude_deg, r.source_latitude_deg, r.source_longitude_deg)))
            rows.append(d)
    return pd.DataFrame(rows)


def fetch_one(args):
    r, out = args
    p = os.path.join(out, "wave", f"{r['id']}.npz")
    if os.path.exists(p):
        return
    import obspy
    from obspy import UTCDateTime
    from pnwstore import WaveformClient
    sys.path.insert(0, os.path.join(HERE, ".."))
    from daily_detection_gpu import clean_stream
    cl = WaveformClient()
    t = UTCDateTime(pd.Timestamp(r["tref"]).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")); t0, t1 = t - WIN_PRE, t + WIN_POST
    n = (WIN_PRE + WIN_POST) * SR
    data, stas = [], []
    for ns in (r["sta"].split(";") if isinstance(r.get("sta"), str) else STATIONS):   # sta: one or ";"-joined
        net, sta = ns.split(".")
        st = obspy.Stream()
        day = UTCDateTime(t0.date)
        while day < t1:                                         # pnwstore: one day per request
            try:
                st += cl.get_waveforms(network=net, station=sta, channel=r.get("cha") if isinstance(r.get("cha"), str) else "?H?", location="*",
                                       starttime=max(t0, day), endtime=min(t1, day + 86400 - 0.01))
            except Exception:
                pass
            day += 86400
        if not len(st):
            continue
        try:
            st = clean_stream(st)
            st.trim(t0, t1, pad=True, fill_value=0)
        except Exception:
            continue
        x = np.zeros((3, n), np.float32)
        for tr in st:
            k = "ZNE".find(tr.stats.channel[-1]) if tr.stats.channel[-1] in "ZNE" else {"1": 1, "2": 2}.get(tr.stats.channel[-1], -1)
            if k >= 0:
                x[k] = tr.data[:n].astype(np.float32) if len(tr.data) >= n else np.pad(tr.data, (0, n - len(tr.data))).astype(np.float32)
        if np.abs(x[0]).max() > 0:
            data.append(x); stas.append(ns)
    np.savez_compressed(p, data=np.array(data), stations=np.array(stas), t0=str(t0))


def pick(out):
    import torch, seisbench.models as sbm, obspy
    from surfcat.pick.model import SuSpecPicker
    from surfcat.pick.evaluate import RUNS, clip_stitch
    dev = "cuda"
    a4 = [SuSpecPicker.load(os.path.join(RUNS, f"a4_s{s}", "best")).to(dev).eval() for s in range(3)]
    pn = {k: sbm.PhaseNet.from_pretrained(k).to(dev).eval() for k in ["stead", "volpick"]}
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    rows = []
    for j, r in enumerate(ev.itertuples()):
        p = os.path.join(out, "wave", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        for x, ns in zip(z["data"], z["stations"]):
            d = dict(id=r.id, group=r.group, station=ns, has_en=bool(np.abs(x[1:]).max() > 0))
            with torch.no_grad():
                pe = np.mean([clip_stitch(m, x.astype(np.float64), dev, classes=(0, 2), stride=1500) for m in a4], axis=0)
            for name, q in zip(["a4_P", "a4_E"], pe):
                d[name], d[name + "_t"] = float(q.max()), q.argmax() / SR
            st = obspy.Stream([obspy.Trace(x[k].astype(np.float64), header=dict(network=ns.split(".")[0], station=ns.split(".")[1],
                               channel="HH" + c, sampling_rate=SR, starttime=obspy.UTCDateTime(str(z["t0"]))))
                               for k, c in enumerate("ZNE")])
            for k, m in pn.items():
                ann = m.annotate(st)
                for ph in "PS":
                    tr = ann.select(channel=f"*_{ph}")
                    if len(tr):
                        q = tr[0].data
                        off = tr[0].stats.starttime - obspy.UTCDateTime(str(z["t0"]))
                        d[f"{k}_{ph}"], d[f"{k}_{ph}_t"] = float(q.max()), off + q.argmax() / tr[0].stats.sampling_rate
            rows.append(d)
        if j % 50 == 0:
            print(j, "/", len(ev), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(out, "picks.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "picks.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "sample_train", "fetch", "pick"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n_eq", type=int, default=150)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "wave"), exist_ok=True)
    ep = os.path.join(a.out, "events.csv")
    if a.stage == "sample":
        sample(a.n, a.n_eq).to_csv(ep, index=False)
    elif a.stage == "sample_train":
        sample_train(a.n, a.n_eq).to_csv(ep, index=False)
    elif a.stage == "fetch":
        ev = pd.read_csv(ep)
        with Pool(a.procs) as p:
            for i, _ in enumerate(p.imap_unordered(fetch_one, [(r, a.out) for r in ev.to_dict("records")])):
                if i % 50 == 0:
                    print("fetched", i, "/", len(ev), flush=True)
    else:
        pick(a.out)


if __name__ == "__main__":
    main()
