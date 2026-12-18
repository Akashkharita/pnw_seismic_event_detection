"""More winter earthquakes for the C144 negative control (eq_control.py had only ~90 fresh-snow vs ~90 no-new-snow eq).

Pool exactly as the cluster_v3 sample (su_cluster.sample_v3): catalog_v3 tier A+B, snr3 >= 18, isolated (no event within
6 dB in the window), label eq. Winter (Nov-Apr, local) eq tagged fresh / none with eq_control's ERA5 snow72 rule; up to
N_EACH of each not already in the sample. Waveforms: feasibility.fetch_one, the same 12-min window and the same v3
station list (<= 8 within 25 km), written to eq_control/wave_multi; then env_store.one into eq_control/env and the
rows appended to eq_control/env/events.csv. Afterwards rerun eq_control.py (no 'envs' argument).

  ~/miniconda3/envs/surface/bin/python src/subtype/eq_more.py
"""
import os, sys
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
sys.path.insert(0, os.path.join(HERE, "..", "cluster"))
os.environ.setdefault("PS_OUT", "/data/wsd01/ak287/source/epoch")
import feasibility as F                                        # noqa: E402
import eq_control as EC                                        # noqa: E402
import env_store as ES                                         # noqa: E402

N_EACH = 1500
WM = os.path.join(EC.O, "wave_multi")
V3_STATIONS = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.OBSR", "UW.RER", "CC.PANH", "UW.LON", "UW.FMW", "CC.MILD", "CC.PARA",
               "CC.COPP", "CC.PR05", "CC.RUSH", "CC.PR04", "CC.OPCH", "CC.LONR"]


def pool():
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "tier", "label", "n_sta", "lat", "lon", "M"])
    c["id"] = "v2_" + c.event_id.astype(str); c["t_onset"] = pd.to_datetime(c.onset_utc, utc=True)
    a = pd.read_parquet("/data/wsd01/ak287/catalog_v3/amps_v3.parquet", columns=["id", "snr_db"])
    c["snr3"] = c.id.map(a.groupby("id").snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:])))
    c = c.sort_values("t_onset").reset_index(drop=True)
    t = c.t_onset.values.astype("datetime64[s]").astype(np.int64); snr = c.snr3.fillna(0).values
    lo = np.searchsorted(t, t - F.LONG_PRE); hi = np.searchsorted(t, t + F.LONG_POST, side="right")
    cand = np.where(c.tier.isin(["A", "B"]).values & (snr >= 18.0) & (c.label == "eq").values)[0]
    iso = np.zeros(len(c), bool)
    for i in cand:
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        iso[i] = not (len(j) and (snr[j] >= snr[i] - 6.0).any())
    return c[iso].copy()


def _fetch(r):
    try:
        return F.fetch_one(dict(r, lat=r["lat_win"], lon=r["lon_win"]), _S, sub="wave_multi")
    except Exception as ex:
        return "error " + repr(ex)[:120]


def _init(sem):
    global _S
    F.init_worker(sem); _S = F.stations(); _S = _S[_S.ns.isin(V3_STATIONS)]


def main():
    import moving_source as MS
    P = pool(); s72, q = EC.snow72(); P = EC.tag(P, "t_onset", s72, q)
    have = set(pd.read_csv(os.path.join(EC.ENV, "events.csv")).id)
    P = P[P.g.notna() & ~P.id.isin(have)]
    rng = np.random.default_rng(7)
    S = pd.concat([g.iloc[rng.choice(len(g), min(N_EACH, len(g)), replace=False)] for _, g in P.groupby("g")])
    print("winter eq pool fresh/none:", P.g.value_counts().to_dict(), "-> fetching", len(S), flush=True)
    S["t0"] = S.t_onset; S["t1"] = S.t_onset
    S["lat_win"] = S.lat.fillna(EC.SUMMIT[0]); S["lon_win"] = S.lon.fillna(EC.SUMMIT[1])
    F.W = EC.O; os.makedirs(WM, exist_ok=True)
    err = 0
    with Pool(8, _init, (Semaphore(4),)) as p:
        for i, s in enumerate(p.imap_unordered(_fetch, S.to_dict("records"), chunksize=1)):
            err += str(s).startswith("error")
            if i % 200 == 0:
                print(f"fetched {i + 1}/{len(S)} errors {err}: {s}", flush=True)
    H = MS.dem()
    E = S[[os.path.exists(os.path.join(WM, f"{i}.npz")) for i in S.id]].copy()
    E = E.assign(kind="eq", cls="eq", group="eq", source="catalog", lat=E.lat_win, lon=E.lon_win)
    E["elev"] = [MS.elev(H, a, b) for a, b in zip(E.lat, E.lon)]
    E = E[["id", "kind", "cls", "group", "lat", "lon", "t0", "source", "elev", "n_sta", "snr3"]]
    with Pool(16, initializer=ES._init, initargs=(EC.ENV, WM)) as p:
        for i, (eid, s) in enumerate(p.imap_unordered(ES.one, E.to_dict("records"), chunksize=4)):
            if i % 300 == 0:
                print("env", i, eid, s, flush=True)
    old = pd.read_csv(os.path.join(EC.ENV, "events.csv"))
    pd.concat([old, E]).drop_duplicates("id").to_csv(os.path.join(EC.ENV, "events.csv"), index=False)
    print("EQMORE_DONE", len(E), "new eq", flush=True)


if __name__ == "__main__":
    main()
