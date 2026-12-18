"""PhD physics lab, E0 (5 Dec 2026): one store of velocity band envelopes for every whole-network event.

Events (full_net/wave_multi, every station within ~25 km): the 765 ref-matched su, the Rainier mass-movement
references (rock fall, ice fall, snow avalanche, debris flow; groups of rock_aval_clean where known: noise windows and
Nisqually 2011 flagged) and the 288 point sources of station_terms.py (PNSN summit LF, located REDPy icequakes).
Location: su from catalog_columns; references their own, flow-log / REDPy ones the catalog v3 su in t0 - 30 .. t0 + 120 s
(else dropped). Per station: counts -> m/s (path_site.to_velocity), bands 1-2, 2-4, 4-8, 8-16 Hz (8-16 Hz only when
fs >= 40), 2-s RMS every DT s, t = 0 at the labelled / catalog time, -120 .. +480 s; noise = median over -115..-30 s.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/env_store.py [--sample]
  --sample: the 34k clustering-sample su on their 8-station cluster_v3 windows -> W/env_store_sample/
Out: W/env_store/<id>.npz (sta, cha, lat, lon, elev, fs, d_km, t, env[n_sta, n_band, n_t], noise[n_sta, n_band]),
     W/env_store/events.csv (id, kind, cls, group, lat, lon, elev, t0, source)
"""
import os, sys, math, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; O = os.path.join(W, "env_store"); WM = os.path.join(W, "full_net", "wave_multi")
BANDS = [(1, 2), (2, 4), (4, 8), (8, 16)]
DT, T0, T1 = 0.5, -120.0, 480.0


def _catalog():
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["onset_utc", "lat", "lon", "M"])
    c["t"] = pd.to_datetime(c.onset_utc, utc=True, format="ISO8601"); return c.dropna(subset=["lat"]).sort_values("t").reset_index(drop=True)


def _locate(U, c):
    tt = c.t.values; keep = []
    for k, r in U.iterrows():
        if r.source not in ("flow log", "REDPy"):
            keep.append(k); continue
        t = pd.Timestamp(r.t0); a = np.searchsorted(tt, (t - pd.Timedelta(seconds=30)).to_datetime64()); b = np.searchsorted(tt, (t + pd.Timedelta(seconds=120)).to_datetime64())
        if b > a:
            j = a + int(np.argmax(c.M.fillna(-9).values[a:b])); U.loc[k, ["lat", "lon"]] = [c.lat[j], c.lon[j]]; keep.append(k)
    return U.loc[keep]


def events():
    import moving_source as MS
    H = MS.dem(); c = _catalog()
    F = pd.read_parquet(os.path.join(W, "full_net", "feats.parquet"), columns=["id", "kind", "cls", "t0"])
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "lat", "lon"])
    S = F[F.kind == "matched"].merge(C, on="id").assign(kind="su", group="su", source="catalog")
    U = pd.read_csv(os.path.join(W, "refs_used.csv")); U = U[U.cls.isin(["rockfall", "ice fall", "snow avalanche", "debris flow"])]
    G = pd.read_csv(os.path.join(W, "rock_aval_clean", "features.csv"), usecols=["id", "group"])
    U = _locate(U.merge(G, on="id", how="left").assign(kind="mm"), c); U["group"] = U.group.fillna(U.cls)
    Pt = pd.read_csv(os.path.join(W, "station_terms", "events.csv")).assign(kind="point", source="point")
    Pt["group"] = Pt.cls
    E = pd.concat([S, U, Pt], ignore_index=True)[["id", "kind", "cls", "group", "lat", "lon", "t0", "source"]]
    E = E[[os.path.exists(os.path.join(WM, f"{i}.npz")) for i in E.id]].drop_duplicates("id").reset_index(drop=True)
    E["elev"] = [MS.elev(H, a, b) for a, b in zip(E.lat, E.lon)]
    return E


def _init(o, wm):
    global O, WM
    O, WM = o, wm


def one(r):
    warnings.filterwarnings("ignore")
    import moving_source as MS
    p = os.path.join(O, f"{r['id']}.npz")
    if os.path.exists(p):
        return r["id"], "skip"
    H = MS.dem()
    z = np.load(os.path.join(WM, f"{r['id']}.npz"), allow_pickle=True); t_start = pd.Timestamp(str(z["start"]))
    off = (pd.Timestamp(r["t0"]) - t_start).total_seconds()
    t = np.arange(T0, T1, DT); rows, env, noi = [], [], []
    for i in range(len(z["data"])):
        x = np.asarray(z["data"][i], float); fs = float(z["fs"][i]); ns, cha = str(z["stations"][i]), str(z["channel"][i])
        if len(x) < (off + 120) * fs or np.allclose(x, 0) or not np.isfinite(x).all():
            continue
        try:
            v = P.to_velocity(ss.detrend(x * ss.windows.tukey(len(x), 0.02)), fs, ns, cha, t_start + pd.Timedelta(off, "s"))
        except Exception:
            v = None
        if v is None:
            continue
        E_ = np.full((len(BANDS), len(t)), np.nan, np.float32); N_ = np.full(len(BANDS), np.nan, np.float32)
        n = int(2 * fs); k = max(int(DT * fs), 1); tt = np.arange(0, len(v) - n, k) / fs + 1.0 - off
        for b, (lo, hi) in enumerate(BANDS):
            if hi > 0.45 * fs + 1e-6 and lo >= 8:
                continue
            y = ss.sosfiltfilt(ss.butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos"), v)
            c = np.cumsum(np.r_[0, y ** 2]); j = np.arange(0, len(y) - n, k); e = np.sqrt((c[j + n] - c[j]) / n)
            E_[b] = np.interp(t, tt, e, left=np.nan, right=np.nan); N_[b] = np.nanmedian(E_[b][(t >= -115) & (t < -30)])
        la, lo_ = float(z["lat"][i]), float(z["lon"][i]); el = MS.elev(H, la, lo_)
        dz = (el - r["elev"]) / 1000 if np.isfinite(el) and np.isfinite(r["elev"]) else 0.0
        d = math.sqrt(((la - r["lat"]) * 110.57) ** 2 + ((lo_ - r["lon"]) * 111.32 * math.cos(math.radians(46.85))) ** 2 + dz ** 2)
        rows.append((ns, cha, la, lo_, el, fs, d)); env.append(E_); noi.append(N_)
    if not rows:
        return r["id"], "empty"
    a = np.array(rows, dtype=object)
    np.savez_compressed(p, sta=a[:, 0].astype(str), cha=a[:, 1].astype(str), lat=a[:, 2].astype(float), lon=a[:, 3].astype(float),
                        elev=a[:, 4].astype(float), fs=a[:, 5].astype(float), d_km=a[:, 6].astype(float), t=t, env=np.array(env), noise=np.array(noi))
    return r["id"], len(rows)


def sample_events():
    """--sample: the clustering-sample su (source_features ids, 8-station cluster_v3 windows, t0 = catalog onset)."""
    import moving_source as MS
    H = MS.dem()
    S = pd.read_csv(os.path.join(P.CL, "sample.csv"), usecols=["id", "label", "t0"]); S = S[S.label == "su"]
    F = pd.read_parquet(os.path.join(W, "source_features.parquet"), columns=["id"])
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "lat", "lon"])
    E = S[S.id.isin(F.id)].merge(C, on="id").dropna(subset=["lat"]).assign(kind="su", cls="su", group="su", source="catalog")
    E["elev"] = [MS.elev(H, a, b) for a, b in zip(E.lat, E.lon)]
    return E[["id", "kind", "cls", "group", "lat", "lon", "t0", "source", "elev"]]


def main():
    global O, WM
    if "--sample" in sys.argv:
        O, WM = os.path.join(W, "env_store_sample"), os.path.join(P.CL, "wave_multi")
    os.makedirs(O, exist_ok=True)
    E = sample_events() if "--sample" in sys.argv else events(); E.to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.groupby(["kind", "group"]).size().to_string(), flush=True)
    with Pool(24, initializer=_init, initargs=(O, WM)) as p:
        for i, (eid, s) in enumerate(p.imap_unordered(one, E.to_dict("records"), chunksize=4)):
            if i % 100 == 0:
                print(i, eid, s, flush=True)
    print("ENV_DONE", flush=True)


if __name__ == "__main__":
    main()
