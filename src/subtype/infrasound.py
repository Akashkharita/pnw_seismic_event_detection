"""Does infrasound separate surface rock/ice falls from icequakes and summit LF earthquakes? (ledger C78 follow-up)

C78: with seismic features, rockfalls are typed summit LF or snow avalanche and ice falls icequake. A rockfall or ice
fall happens at the surface and should send sound into the air; an earthquake inside the edifice or glacier should
send little. The CC/UW infrasound arrays around Rainier start in mid 2020 (MIRR, ARAT, SIFT, KAUT, PARA, OPCH, CRBN,
GTWY), more in Sep 2022 (COPP, MILD, TAVI, TABR, WOW, RER), so only references after mid 2020 can be tested.

Per event, one element (lowest location code) per array within INFRA_KM of the source, same window as the seismic
multi-station fetch (t0 - 120 s to t0 + 600 s). Envelope = 2-s RMS of the 1-10 Hz band.
  i_snr_db    : median of the 3 best station SNRs (peak in t0-20 .. t0+300 s over the median of t0-120 .. t0-20 s)
  i_n_det     : stations with SNR >= DET_DB, i_frac_det the share of stations
  i_delay_res : median |infra peak - seismic peak - distance / 0.34 km/s| over detecting stations (an acoustic source
                at the event location gives about 0)
  i_n_coh, i_frac_coh, i_coh_snr_db: stations whose peak (SNR >= DET_DB) lies within COH_S of the expected acoustic
                arrival, their share, and the best such SNR (0 when none): an infrasound detection tied to the event
  i_minus_s_db: i_snr_db minus the best seismic station SNR, same envelope (s_peak_db)

  ~/miniconda3/envs/surface/bin/python src/subtype/infrasound.py stations|fetch|features|test|rule
Out: W/infra/stations.csv, W/infra/<id>.npz, W/infra/features.csv, data/subtype/infrasound.txt
"""
import os, sys, io, argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
import feasibility as F

D = os.path.join(F.W, "infra")
T_START = "2020-07-14"
INFRA_KM, DET_DB, C_AIR, COH_S = 30.0, 6.0, 0.34, 20.0
RULE_S, RULE_N = 10.0, 3
URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"
OUT = os.path.join(F.REPO, "data", "subtype", "infrasound.txt")


def stations():
    import requests
    r = requests.get("https://service.earthscope.org/fdsnws/station/1/query", timeout=120, params=dict(
        latitude=F.VOLC["Rainier"][0], longitude=F.VOLC["Rainier"][1], maxradius=0.45, channel="BDF,HDF,CDF", level="channel", format="text"))
    S = pd.read_csv(io.StringIO(r.text), sep="|")
    S.columns = [c.strip().strip("#").strip() for c in S.columns]
    S = S[S.Network.isin(["CC", "UW"])].copy()
    S["Location"] = S.Location.fillna("").astype(str).str.zfill(2).where(S.Location.notna(), "")
    S["start"] = pd.to_datetime(S.StartTime, utc=True)
    S["end"] = pd.to_datetime(S.EndTime, utc=True).fillna(pd.Timestamp("2100-01-01", tz="UTC"))
    S = S.rename(columns=dict(Network="net", Station="sta", Location="loc", Channel="cha", Latitude="lat", Longitude="lon", SampleRate="fs"))
    S[["net", "sta", "loc", "cha", "lat", "lon", "fs", "start", "end"]].to_csv(os.path.join(D, "stations.csv"), index=False)
    print(S.groupby(["net", "sta"]).start.min().to_string())


def events():
    V = pd.read_csv(os.path.join(F.W, "refs_v2.csv"))
    V["t"] = pd.to_datetime(V.t0, utc=True, format="ISO8601")
    loc = pd.concat([pd.read_csv(os.path.join(F.W, f))[["id", "lat", "lon"]] for f in ("refs.csv", "mora/windows.csv")])
    V = V.drop(columns=[c for c in ("lat", "lon") if c in V]).merge(loc.drop_duplicates("id"), on="id", how="left")
    return V[(V.volcano == "Rainier") & (V.t >= T_START)].reset_index(drop=True)


def pick(S, t, lat, lon):
    """One channel per array active at t within INFRA_KM: lowest location code, BDF before HDF before CDF."""
    s = S[(S.start <= t) & (S.end > t)].copy()
    s["d"] = F.km(s.lat, s.lon, lat, lon)
    s = s[s.d <= INFRA_KM]
    s["rank"] = s.cha.map({"BDF": 0, "HDF": 1, "CDF": 2})
    return s.sort_values(["sta", "loc", "rank"]).drop_duplicates("sta")


def get(net, sta, loc, cha, a, b):
    import requests
    from relabel_stream import es_token
    q = dict(net=net, sta=sta, loc=loc or "--", cha=cha, start=a.strftime("%Y-%m-%dT%H:%M:%S"), end=b.strftime("%Y-%m-%dT%H:%M:%S"), nodata=404)
    for k in range(5):
        h = {"User-Agent": "rainier-infra (UW ESS)"}
        tok = es_token()
        if tok:
            h["Authorization"] = "Bearer " + tok
        try:
            r = requests.get(URL, params=q, headers=h, timeout=120)
        except requests.RequestException:
            time.sleep(10 * (k + 1)); continue
        if r.status_code == 200:
            return r.content
        if r.status_code in (204, 404):
            return b""
        time.sleep(int(r.headers.get("Retry-After", 10 * (k + 1))))
    return b""


def fetch_one(r, S):
    import obspy
    p = os.path.join(D, f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    t = r["t"]
    a, b = t - pd.Timedelta(seconds=F.LONG_PRE), t + pd.Timedelta(seconds=F.LONG_POST)
    data, names, fs, dist = [], [], [], []
    for s in pick(S, t, r["lat"], r["lon"]).itertuples():
        buf = get(s.net, s.sta, s.loc, s.cha, a, b)
        if not buf:
            continue
        st = obspy.read(io.BytesIO(buf))
        st.merge(fill_value=0)
        tr = st[0]
        if tr.stats.npts < 0.8 * (b - a).total_seconds() * tr.stats.sampling_rate:
            continue
        off = int(round((pd.Timestamp(tr.stats.starttime.datetime, tz="UTC") - a).total_seconds() * tr.stats.sampling_rate))
        x = tr.data.astype(np.float32)
        x = np.concatenate([np.zeros(max(off, 0), np.float32), x[max(-off, 0):]])
        data.append(x); names.append(f"{s.net}.{s.sta}"); fs.append(tr.stats.sampling_rate); dist.append(s.d)
    np.savez_compressed(p + ".tmp.npz", data=np.array(data, dtype=object), stations=np.array(names), fs=np.array(fs),
                        dist=np.array(dist), start=str(a), allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return len(names)


def fetch():
    S = pd.read_csv(os.path.join(D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    S["lat"] = S.lat.astype(float); S["lon"] = S.lon.astype(float)
    E = events().to_dict("records")
    print(len(E), "events", flush=True)
    with ThreadPoolExecutor(6) as ex:
        for i, n in enumerate(ex.map(lambda r: fetch_one(r, S), E)):
            if i % 25 == 0:
                print(f"{i + 1}/{len(E)}: {n}", flush=True)
    print("FETCH_DONE", flush=True)


def env(x, fs, lo=1.0, hi=10.0, win=2.0):
    from scipy.signal import butter, sosfiltfilt
    x = x - np.mean(x)
    y = sosfiltfilt(butter(4, [lo, min(hi, 0.45 * fs)], "band", fs=fs, output="sos"), x)
    n = int(win * fs)
    e = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, "same"))
    return e[::n // 2], 2.0 / win * 1.0           # one value per half window, so time step = win / 2


def snr_and_peak(x, fs):
    e, _ = env(x, fs)
    dt = 1.0                                       # half of the 2-s window
    tt = np.arange(len(e)) * dt - F.LONG_PRE       # seconds after t0
    pre = e[(tt >= -F.LONG_PRE + 5) & (tt < -20)]
    sig = (tt >= -20) & (tt <= 300)
    if len(pre) < 10 or not sig.any():
        return np.nan, np.nan
    noise = np.median(pre[pre > 0]) if (pre > 0).any() else 0
    if noise <= 0:
        return np.nan, np.nan
    k = np.argmax(np.where(sig, e, -1))
    return 20 * np.log10(e[k] / noise), tt[k]


def seismic_peak(id_):
    for sub in ("wave_multi", "mora_multi"):
        p = os.path.join(F.W, sub, f"{id_}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            best = (-np.inf, np.nan)
            for x, fs in zip(z["data"], z["fs"]):
                if len(x) < 100:
                    continue
                s, t = snr_and_peak(np.asarray(x, float), fs)
                if np.isfinite(s) and s > best[0]:
                    best = (s, t)
            return best
    return (np.nan, np.nan)


def features():
    E = events()
    rows = []
    for r in E.itertuples():
        p = os.path.join(D, f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        s_db, s_t = seismic_peak(r.id)
        st = []
        for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
            snr, tp = snr_and_peak(np.asarray(x, float), fs)
            if np.isfinite(snr):
                st.append((nm, snr, tp, d))
        if not st:
            rows.append(dict(id=r.id, i_n_sta=0)); continue
        q = pd.DataFrame(st, columns=["sta", "snr", "tp", "d"])
        det = q[q.snr >= DET_DB]
        res = (det.tp - s_t - det.d / C_AIR).abs()
        coh = det[res <= COH_S]                    # peak where sound from the source should arrive
        rows.append(dict(id=r.id, i_n_sta=len(q), i_snr_db=np.median(np.sort(q.snr)[-3:]), i_n_det=len(det),
                         i_frac_det=len(det) / len(q), i_delay_res=res.median() if len(det) else np.nan,
                         i_n_coh=len(coh), i_frac_coh=len(coh) / len(q),
                         i_coh_snr_db=coh.snr.max() if len(coh) else 0.0,
                         s_peak_db=s_db, i_stations=" ".join(q.sta.str.split(".").str[1])))
    X = pd.DataFrame(rows).merge(E[["id", "cls", "t0", "source", "episode"]], on="id")
    X["i_minus_s_db"] = X.i_snr_db - X.s_peak_db
    X.to_csv(os.path.join(D, "features.csv"), index=False)
    print(len(X), "events with infrasound features")


def test():
    from sklearn.metrics import roc_auc_score
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    X = pd.read_csv(os.path.join(D, "features.csv"))
    X = X[X.i_n_sta >= 2].copy()
    IC = ["i_snr_db", "i_frac_det", "i_n_det", "i_delay_res", "i_minus_s_db", "i_n_coh", "i_frac_coh", "i_coh_snr_db"]
    L = [f"Rainier references since {T_START} with >= 2 infrasound stations: {len(X)}",
         X.groupby("cls")[IC + ["i_n_sta"]].median().round(1).to_string(),
         "\nshare with sound at the expected arrival on >= 2 stations (i_n_coh >= 2): " + X.assign(d=X.i_n_coh >= 2).groupby("cls").d.mean().round(2).to_string()]
    surf = X.cls.isin(["rockfall", "ice fall"])
    quake = X.cls.isin(["icequake", "summit LF"])
    B = X[surf | quake]
    yb = B.cls.isin(["rockfall", "ice fall"]).astype(int)
    L.append(f"\nrock/ice fall ({yb.sum()}) vs icequake + summit LF ({(1 - yb).sum()}), single-feature AUC:")
    for c in IC + ["s_peak_db"]:
        v = B[c].fillna(B[c].median() if c != "i_delay_res" else 999)
        L.append(f"  {c:14s} {roc_auc_score(yb, v if c != 'i_delay_res' else -v):.2f}")
    # 6-class model on the same events: seismic features alone vs seismic + infrasound, episode held out
    V = pd.read_csv(os.path.join(F.W, "features_v2.csv"))
    M = V.merge(X[["id"] + IC], on="id")
    SC = F.LONG_FEATURES + F.MULTI_FEATURES
    for name, cols in [("seismic only", SC), ("seismic + infrasound", SC + IC), ("infrasound only", IC)]:
        acc = []
        for seed in range(5):
            pred = np.empty(len(M), object)
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(M, M.cls, M.episode):
                med = M.iloc[tr][cols].median()
                m = RandomForestClassifier(400, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=16)
                m.fit(M.iloc[tr][cols].fillna(med), M.cls.iloc[tr])
                pred[te] = m.predict(M.iloc[te][cols].fillna(med))
            acc.append(pd.Series(pred == M.cls.to_numpy()).groupby(M.cls.to_numpy()).mean())
        L.append(f"\n{name}: recall per class, episode held out, mean of 5 seeds\n" + pd.concat(acc, axis=1).mean(1).round(2).to_string())
    L.append("\nclass counts: " + M.cls.value_counts().to_dict().__repr__())
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def rule():
    """Simple physical rule instead of a trained model: sound arrives where and when a surface source predicts.
    Per station: SNR >= DET_DB and |infra peak - seismic peak - distance / C_AIR| <= RULE_S; fires on >= RULE_N stations.
    The grid behind the choice (RULE_S 10/15/20/30 s, 6/10 dB, 2/3/4 stations) is in the ledger (C79)."""
    E = events()
    rows = []
    for r in E.itertuples():
        z = np.load(os.path.join(D, f"{r.id}.npz"), allow_pickle=True)
        s_db, s_t = seismic_peak(r.id)
        for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
            snr, tp = snr_and_peak(np.asarray(x, float), fs)
            if np.isfinite(snr):
                rows.append((r.id, r.cls, r.episode, nm, snr, abs(tp - s_t - d / C_AIR)))
    Q = pd.DataFrame(rows, columns=["id", "cls", "episode", "sta", "snr", "res"])
    Q.to_csv(os.path.join(D, "per_station.csv"), index=False)
    g = Q.assign(h=(Q.snr >= DET_DB) & (Q.res <= RULE_S)).groupby(["id", "cls", "episode"]).agg(n_coh=("h", "sum"), n_sta=("h", "size")).reset_index()
    g["fires"] = g.n_coh >= RULE_N
    t = g.groupby("cls").agg(fires=("fires", "sum"), n=("fires", "size"), share=("fires", "mean")).round(2)
    L = [f"\nrule: sound within {RULE_S:.0f} s of the expected acoustic arrival at >= {RULE_N} stations (SNR >= {DET_DB:.0f} dB)",
         t.to_string(), g[g.cls.isin(["rockfall", "ice fall"])].sort_values("id").to_string(index=False)]
    open(OUT, "a").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["stations", "fetch", "features", "test", "rule"])
    dict(stations=stations, fetch=fetch, features=features, test=test, rule=rule)[ap.parse_args().step]()
