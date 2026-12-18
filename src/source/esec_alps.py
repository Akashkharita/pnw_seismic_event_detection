"""ESEC rock falls and rock/ice avalanches in the European Alps: 3-comp waveforms from EIDA, for the theory test (8 Dec 2026).

Cascades ESEC has only 5 falls (C121); the Alps add ~25 documented rock falls (and ~10 rock/ice avalanches), mostly larger
than Rainier's. Events: ESEC v4, Country CH / FR / AT / IT, classes from esec_world._cls (fall, rock-ice avalanche, ice
avalanche), start >= 2001. Stations from the EIDA routing service (obspy RoutingClient 'eida-routing'): HH? / EH? / BH?
channels (no accelerometers) open at the event, within KM of the event, tried nearest first; kept when Z + two horizontals
of one instrument with one sampling rate cover >= 80% of t0 - 60 ... t0 + 240 s; up to N_KEEP. Raw counts, as fetch3c.
Saved in the fetch3c format (W/full_net/wave3c/<id>.npz) so pn_wide.one and theory_label._env1 read them unchanged.
  ~/miniconda3/envs/surface/bin/python src/source/esec_alps.py events|fetch
Out: W/audit/esec_alps/{events.csv, ids.txt, fetch.log}, W/full_net/wave3c/esecA<Eid>.npz
"""
import os, sys, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import esec_world as EW
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/esec_alps"; I3 = f"{W}/full_net/wave3c"
KM, N_KEEP, PRE, POST = 30.0, 3, 60, 240


def events():
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(EW.ESEC, encoding="utf-8-sig"); d["cls"] = d.Type.map(EW._cls); d = d[d.cls.notna() & d.Country.isin(["CH", "FR", "AT", "IT"])].copy()
    d["Latitude"] = pd.to_numeric(d.Latitude, errors="coerce"); d["Longitude"] = pd.to_numeric(d.Longitude, errors="coerce")
    d["t0"] = pd.to_datetime(d.StartTime, errors="coerce").dt.tz_localize("UTC"); d = d[d.t0 >= "2001-01-01"]
    E = pd.DataFrame(dict(id="esecA" + d.Eid.astype(str), t0=d.t0.astype(str), lat=d.Latitude.values, lon=d.Longitude.values,
                          cls=d.cls.values, type=d.Type.values, name=d.Name.values, volume=d.Volume.values))
    E.to_csv(f"{O}/events.csv", index=False); open(f"{O}/ids.txt", "w").write("\n".join(E.id)); print(len(E), "events", E.cls.value_counts().to_dict())


def fetch_one(r):
    p = f"{I3}/{r['id']}.npz"
    if os.path.exists(p):
        return r["id"], "skip"
    warnings.filterwarnings("ignore")
    from obspy import UTCDateTime
    from obspy.clients.fdsn import RoutingClient
    from obspy.geodetics import gps2dist_azimuth
    c = RoutingClient("eida-routing"); t0 = UTCDateTime(pd.Timestamp(r["t0"]).to_pydatetime()); a, b = t0 - PRE, t0 + POST
    try:
        inv = c.get_stations(latitude=r["lat"], longitude=r["lon"], maxradius=KM / 111.2, channel="HH?,EH?,BH?", starttime=a, endtime=b, level="channel")
    except Exception as ex:
        return r["id"], "no stations " + repr(ex)[:60]
    sta = {}
    for net in inv:
        for s in net:
            d = gps2dist_azimuth(r["lat"], r["lon"], s.latitude, s.longitude)[0] / 1000
            sta[(net.code, s.code)] = d
    keep = {}
    for (nc, sc), d in sorted(sta.items(), key=lambda x: x[1]):
        if len(keep) >= N_KEEP:
            break
        try:
            st = c.get_waveforms(network=nc, station=sc, location="*", channel="HH?,EH?,BH?", starttime=a, endtime=b)
        except Exception:
            continue
        if not len(st):
            continue
        st.merge(fill_value=0)
        for band in sorted({tr.stats.channel[:2] for tr in st}, key=lambda x: {"HH": 0, "BH": 1, "EH": 2}.get(x, 3)):
            z = st.select(channel=band + "Z"); h = [tr for tr in st if tr.stats.channel[:2] == band and tr.stats.channel[2] in "EN12"]
            if len(z) and len(h) >= 2:
                trs = [max(z, key=lambda x: x.stats.npts)] + sorted(h, key=lambda x: x.stats.channel)[:2]
                fs = trs[0].stats.sampling_rate; n = min(t.stats.npts for t in trs)
                if n < 0.8 * (b - a) * fs or any(t.stats.sampling_rate != fs for t in trs):
                    continue
                keep[f"{nc}.{sc}"] = dict(data=np.stack([t.data[:n].astype(np.float32) for t in trs]), fs=fs, d_km=float(d),
                                          cha=[t.stats.channel for t in trs], start=str(trs[0].stats.starttime))
                break
    np.savez_compressed(p + ".tmp.npz", sites=np.array([keep], dtype=object), t0=str(r["t0"]), allow_pickle=True); os.replace(p + ".tmp.npz", p)
    return r["id"], f"{len(keep)} stations " + ", ".join(f"{k} {v['d_km']:.1f}km" for k, v in keep.items())


def fetch():
    E = pd.read_csv(f"{O}/events.csv")
    with Pool(6) as pool:
        for i, s in pool.imap_unordered(fetch_one, E.to_dict("records")):
            print(i, s, flush=True)
    print("ALPS_FETCH_DONE", flush=True)


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
