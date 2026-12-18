"""Long su: the sampled su whose network envelope duration exceeds DUR_S, with waveforms for the gallery page (10 Dec 2026).

Events: physics_catalog/dur_map.parquet (33k su of the physics-catalog sample, dur_e_bb_r = distance- and station-reduced
network duration, catalog location and time) with dur_e_bb_r > DUR_S.
  events   -> O/events.csv (id, kind, cls, lat, lon, t0 = catalog time, dur, M, ...)
  fetch    seismic network (wave_multi), 3-component stations (wave3c) and, for 2020+, every infrasound sensor
           (loud_infra.fetch with O switched to this folder); then O/infra/<id>.npz = first sensor of each array
  locate   loud_infra.locate with the acoustic window opened to the event length (see locate())
  ~/miniconda3/envs/surface/bin/python src/subtype/long_su.py events|fetch|locate
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loud_infra as LI                                        # noqa: E402

O = "/data/wsd01/ak287/subtype/infra_scan/long70"
DUR_S = 70.0


def events():
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet")
    D = D[D.dur_e_bb_r > DUR_S].dropna(subset=["lat", "lon"])
    os.makedirs(O, exist_ok=True)
    D.assign(kind="long", cls="su", t0=pd.to_datetime(D.t, utc=True), s_t=np.nan, dur=D.dur_e_bb_r)[
        ["id", "kind", "cls", "lat", "lon", "t0", "s_t", "dur", "M", "sector", "d_summit_km", "n_sta", "snr_db", "p_F", "year", "month"]
    ].to_csv(os.path.join(O, "events.csv"), index=False)
    print(len(D), "events with network duration >", DUR_S, "s")


def fetch():
    LI.O = O
    LI.fetch()
    E = pd.read_csv(os.path.join(O, "events.csv")); os.makedirs(os.path.join(O, "infra"), exist_ok=True); n = 0
    for r in E.itertuples():
        p = os.path.join(O, "wave", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        sites = np.load(p, allow_pickle=True)["sites"].item()
        if not sites:
            continue
        k = sorted(sites, key=lambda q: sites[q]["d"])
        np.savez_compressed(os.path.join(O, "infra", f"{r.id}.npz"), data=np.array([sites[q]["x"][0] for q in k], dtype=object),
                            stations=np.array(["CC." + q for q in k]), fs=np.array([sites[q]["fs"] for q in k]),
                            dist=np.array([sites[q]["d"] for q in k]), start=str(pd.Timestamp(r.t0) - pd.Timedelta(seconds=LI.PRE)),
                            allow_pickle=True)
        n += 1
    print(n, "events with infrasound", "LONG_FETCH_DONE", flush=True)


def locate():
    """loud_infra.locate on these events, with the acoustic window opened to the event's length: s_t = seismic onset
    (first-arrival time at the nearest station of the gallery record section minus d / 3 km/s; 0 = catalog time if none)
    and tail = network duration + 30 s instead of 45 s after the seismic peak. Envelope peak times only come from the
    infrasound scan (13 events), so most fits are back azimuth only."""
    import json
    ev = os.path.join(HERE, "..", "..", "dashboard", "long_su", "ev")
    E = pd.read_csv(os.path.join(O, "events.csv")); st = []
    for i in E.id:
        p = os.path.join(ev, f"{i}.json"); rec = json.load(open(p))["rec"] if os.path.exists(p) else []
        r0 = next((s for s in rec if s["tf"] is not None and np.isfinite(s["tf"])), None)
        st.append(r0["tf"] - r0["d"] / 3.0 if r0 else 0.0)
    E.assign(s_t=np.round(st, 1), tail=np.round(E.dur + 30)).to_csv(os.path.join(O, "events.csv"), index=False)
    LI.O = O
    LI.locate()
    A = json.load(open(os.path.join(O, "alt_locs.json")))
    for a in A.values():
        a["note"] = a["note"].replace("from the seismic peak", "from the seismic onset")
    json.dump(A, open(os.path.join(O, "alt_locs.json"), "w"))


if __name__ == "__main__":
    dict(events=events, fetch=fetch, locate=locate)[sys.argv[1]]()
