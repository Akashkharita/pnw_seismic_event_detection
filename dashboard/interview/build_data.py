"""Data for the interview dashboard (dashboard/interview): five panels on the Rainier surface-event catalogue.

  map       located su (final catalogue, u90 <= 3 km) binned on a 0.25 km grid within +-13 km of the summit, all and per
            season; located earthquakes for contrast; stations (first day, distance); 2021 glacier outlines and the
            +-13 km basemap crop (dashboard/big_picture/data)
  waves     four events, nearest station with good SNR, 1-20 Hz vertical: Liberty Cap rock/ice fall 2020-07-16 (ESEC,
            with infrasound), Nisqually ice fall 2019-06-02 (NPS), Kautz snow avalanche 2024-02-26 (NPS), a ComCat
            earthquake; min/max trace, spectrogram PNG; infrasound trace for the Liberty Cap event
  trend     monthly su detections and mean active stations (dashboard/trends/data.json), and the fixed-station corrected
            rate per year with the 15-year factor (su_budget step 3)
  season    su per day by calendar month 2011-2025 (median and IQR over years), all su and M >= 1; ERA5 temperature,
            precipitation and snowfall at the summit grid point by month
  space     sample su (source features after path/site correction): rise time vs source duration density, the
            reference events, and a continuous falls-and-flows score (logistic regression on the references, mass
            movements vs icequakes + summit LF, all_ok features) with its distribution
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python dashboard/interview/build_data.py
Out: dashboard/interview/data.json
"""
import os, sys, json, io, base64
import numpy as np, pandas as pd
import scipy.signal as ss

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(REPO, "src", "source")); sys.path.insert(0, os.path.join(REPO, "src", "subtype"))
import path_site as P                                          # noqa: E402
OUT = os.path.join(REPO, "dashboard", "interview")
SLAT, SLON = 46.85194, -121.76009
KX, KY, R, DX = 111.32 * np.cos(np.radians(46.85194)), 110.57, 13.0, 0.25
SUB = "/data/wsd01/ak287/subtype"


def km(lat, lon):
    return (np.asarray(lon) - SLON) * KX, (np.asarray(lat) - SLAT) * KY


def grid(x, y):
    e = np.arange(-R, R + DX / 2, DX)
    h, _, _ = np.histogram2d(y, x, [e, e])
    return h[::-1].astype(int)                               # row 0 = north


def sparse(h):
    i, j = np.nonzero(h)
    return [[int(a), int(b), int(h[a, b])] for a, b in zip(i, j)]


def map_data():
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "lat", "lon", "u90_km", "t_onset"])
    C = C[C.lat.notna() & (C.u90_km <= 3)]
    out = {}
    s = C[C.label == "su"]; x, y = km(s.lat, s.lon)
    mo = pd.to_datetime(s.t_onset, utc=True, format="ISO8601").dt.tz_convert("America/Los_Angeles").dt.month.to_numpy()
    out["su"] = dict(all=sparse(grid(x, y)), n=int(len(s)))
    for nm, ms in [("winter", [12, 1, 2]), ("spring", [3, 4, 5]), ("summer", [6, 7, 8]), ("fall", [9, 10, 11])]:
        m = np.isin(mo, ms); out["su"][nm] = sparse(grid(x[m], y[m])); out["su"]["n_" + nm] = int(m.sum())
    e = C[C.label == "eq"]; xe, ye = km(e.lat, e.lon); out["eq"] = dict(all=sparse(grid(xe, ye)), n=int(len(e)))
    st = pd.read_csv(os.path.join(REPO, "data", "trends", "stations.csv"))
    sx, sy = km(st.lat, st.lon)
    out["stations"] = [dict(n=f"{a}.{b}", x=round(float(u), 2), y=round(float(v), 2), first=f, d=float(d)) for a, b, u, v, f, d in
                       zip(st.net, st.sta, sx, sy, st["first"], st.d_summit_km) if abs(u) <= R and abs(v) <= R]
    G = json.load(open(os.path.join(REPO, "dashboard", "big_picture", "data", "glaciers.json")))
    out["glaciers"] = [r for f in G["surveys"]["2021"] if f["t"] == "Glacier" for r in f["r"]]
    out["glacier_labels"] = G["labels"]
    out["R"], out["dx"] = R, DX
    out["basemap"] = {k: "data:image/jpeg;base64," + base64.b64encode(open(os.path.join(REPO, "dashboard", "big_picture", "data", f"gl_basemap_{k}.jpg"), "rb").read()).decode()
                      for k in ("light", "dark")}
    return out


def spec_png(x, fs):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, t, S = ss.spectrogram(x, fs, nperseg=int(2 * fs), noverlap=int(1.8 * fs))
    k = (f >= 1) & (f <= 20); L = 10 * np.log10(S[k] + 1e-30); L = np.clip(L, np.percentile(L, 5), np.percentile(L, 99.7))
    fig = plt.figure(figsize=(6, 1.6), dpi=110); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(L, origin="lower", aspect="auto", cmap="magma", extent=[t[0], t[-1], 1, 20], interpolation="bilinear")
    b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), float(t[0]), float(t[-1])


def minmax(x, n=700):
    k = len(x) // n; x = x[:k * n].reshape(n, k)
    return np.round(x.min(1), 3).tolist(), np.round(x.max(1), 3).tolist()


def wave(path, lat, lon, pre=20, post=100, pick=None):
    z = np.load(path, allow_pickle=True); start = pd.Timestamp(str(z["start"]))
    best = None
    for i, (x, fs, ns) in enumerate(zip(z["data"], z["fs"], z["stations"])):
        x = np.asarray(x, float); fs = float(fs)
        if len(x) < 400 * fs or not np.isfinite(x).all() or np.allclose(x, 0) or fs < 40:
            continue
        if pick and str(ns) != pick:
            continue
        y = ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), ss.detrend(x))
        i0 = int((120 - 90) * fs); nz = np.std(y[:i0]); pk = np.max(np.abs(y[i0:]))
        snr = pk / nz if nz > 0 else 0
        st = pd.read_csv(os.path.join(REPO, "data", "trends", "stations.csv")); st["ns"] = st.net + "." + st.sta
        row = st[st.ns == str(ns)]
        d = float(np.hypot((row.lon.iloc[0] - lon) * KX, (row.lat.iloc[0] - lat) * KY)) if len(row) else 99.0
        score = snr / (1 + d / 4)
        if best is None or score > best[0]:
            best = (score, str(ns), fs, y, d, snr)
    _, ns, fs, y, d, snr = best
    on = 120.0
    a, b = int((on - pre) * fs), int((on + post) * fs); y = y[a:b] / np.max(np.abs(y[a:b]))
    lo, hi = minmax(y); png, t0, t1 = spec_png(y, fs)
    return dict(station=ns, dist_km=round(d, 1), snr=round(float(snr), 1), t0=-pre, t1=post, lo=lo, hi=hi, spec=png, spec_t=[t0 - pre, t1 - pre],
                start=str(start + pd.Timedelta(seconds=on - pre)))


def infra(path, lat, lon):
    """The infrasound array with the clearest arrival: quiet between the seismic onset and the expected acoustic arrival
    (distance / 0.34 km/s), loud in the minute after it. t = seconds from the window start + 120 s (the catalog onset)."""
    z = np.load(path, allow_pickle=True)
    st = pd.read_csv(os.path.join(SUB, "infra", "stations.csv")).drop_duplicates("sta").set_index("sta")
    best = None
    for x, fs, ns in zip(z["data"], z["fs"], z["stations"]):
        x = np.asarray(x, float); fs = float(fs)
        if not np.isfinite(x).all() or np.allclose(x, 0):
            continue
        y = ss.sosfiltfilt(ss.butter(4, [1, min(10, 0.45 * fs)], "bandpass", fs=fs, output="sos"), ss.detrend(x))
        t = np.arange(len(y)) / fs - 120; q = st.loc[str(ns).split(".")[1]]; d = float(np.hypot((q.lon - lon) * KX, (q.lat - lat) * KY)); ex = d / 0.34
        env = np.sqrt(np.convolve(y ** 2, np.ones(int(2 * fs)) / int(2 * fs), "same")); nz = np.median(env[(t > -100) & (t < -5)])
        score = np.max(env[(t > ex) & (t < ex + 60)]) / max(np.max(env[(t > 0) & (t < ex - 5)]), nz)
        if best is None or score > best[0]:
            on = float(t[(t > ex - 15) & (env > 4 * nz)][0])
            best = (score, str(ns), y, t, d, ex, on)
    return best[1:]


def waves():
    R_ = pd.read_csv(os.path.join(SUB, "refs.csv")).set_index("id"); M = pd.read_csv(os.path.join(SUB, "mora", "windows_v2.csv")).set_index("id")
    ev = []
    r = R_.loc["esec177"]; w = wave(os.path.join(SUB, "wave_multi", "esec177.npz"), r.lat, r.lon, 20, 160)
    ns, y, t, dkm, ex, on = infra(os.path.join(SUB, "infra", "esec177.npz"), r.lat, r.lon)
    k = (t >= -20) & (t <= 160); yy = y[k] / np.max(np.abs(y[k])); lo, hi = minmax(yy, 500)
    w["infra"] = dict(station=ns, lo=lo, hi=hi, t0=float(t[k][0]), t1=float(t[k][-1]), onset=round(on, 1), dist_km=round(dkm, 1), expected=round(ex, 1))
    ev.append(dict(key="rockfall", title="Rock and ice fall", when="16 Jul 2020, 04:26 UTC", where="Liberty Cap", conf="USGS ESEC catalogue (~10⁵ m³); heard by 4 infrasound arrays",
                   **w))
    for key, eid, title, where, conf, post in [("icefall", "mora143", "Ice fall", "Nisqually Glacier", "NPS geologist report (onset seen at RCM)", 100),
                                               ("avalanche", "mora170", "Snow avalanche", "Kautz / Mildred Point", "NPS report, D4+ avalanche", 200)]:
        r = M.loc[eid]
        w = wave(os.path.join(SUB, "mora_v2_multi", f"{eid}.npz"), r.lat, r.lon, 20, post)
        ev.append(dict(key=key, title=title, when=pd.Timestamp(r.onset).strftime("%-d %b %Y, %H:%M UTC"), where=where, conf=conf, **w))
    A = P.eq_rows(key=False)
    E = A.groupby("id").agg(lat=("latitude", "first"), lon=("longitude", "first"), mag=("mag", "first"), depth=("depth", "first"), t0=("t0", "first"), snr=("snr_db", "max")).reset_index()
    E["d"] = np.hypot(*km(E.lat, E.lon)); E = E[(E.mag >= 1.3) & (E.mag <= 2.5) & (E.d <= 8)].sort_values("snr", ascending=False)
    e = E.iloc[0]
    w = wave(os.path.join(P.CL, "wave_multi", f"{e.id}.npz"), e.lat, e.lon, 20, 100)
    ev.append(dict(key="earthquake", title="Earthquake", when=pd.Timestamp(e.t0).strftime("%-d %b %Y, %H:%M UTC"), where=f"{e.d:.0f} km from the summit, " + (f"{e.depth:.0f} km deep" if e.depth >= 1 else "shallow"),
                   conf=f"PNSN / ComCat M{e.mag:.1f}", **w))
    return ev


def trend():
    d = json.load(open(os.path.join(REPO, "dashboard", "trends", "data.json")))
    b = d["budget"]["A"]
    return dict(months=d["months"], su=d["monthly"]["su"], n_sta=d["n_sta_month"], rate_fixed=b["3 - bad RCS months"]["rate"], f_fixed=b["3 - bad RCS months"]["f"],
                rate_asis=b["0 as is"]["rate"], f_asis=b["0 as is"]["f"])


def season():
    """su per day by calendar month (local time), 2011-2025: median and IQR over years, all su and M >= 1; ERA5 at the summit grid point."""
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "M"])
    s = C[C.label == "su"].copy(); t = pd.to_datetime(s.t_onset, utc=True, format="ISO8601").dt.tz_convert("America/Los_Angeles")
    s["m"], s["y"] = t.dt.month.to_numpy(), t.dt.year.to_numpy()
    days = pd.Series([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))
    out = dict(month=list(range(1, 13)), years=[2011, 2025])
    for k, x in [("all", s), ("m1", s[s.M >= 1])]:
        r = x[(x.y >= 2011) & (x.y <= 2025)].groupby(["y", "m"]).size().unstack().reindex(columns=range(1, 13)).fillna(0) / days
        out[k] = dict(q25=r.quantile(0.25).round(2).tolist(), med=r.median().round(2).tolist(), q75=r.quantile(0.75).round(2).tolist(), mean=round(float(r.median().mean()), 2))
    j = json.load(open("/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"))["hourly"]
    W = pd.DataFrame(dict(t=pd.to_datetime(j["time"]), T=j["temperature_2m"], P=j["precipitation"], snow=j["snowfall"])).set_index("t")
    Wm = W.resample("MS").agg(dict(T="mean", P="sum", snow="sum")); c = Wm.groupby(Wm.index.month).mean()
    out.update(temp=c["T"].round(1).tolist(), precip=c["P"].round(0).tolist(), snow=c["snow"].round(0).tolist())
    return out


def space():
    from source_blind import fit_score
    W = P.W
    sets = json.load(open(os.path.join(W, "source_tests_honest.json")))["sets"]; cols = sets["all_ok"]
    S = pd.read_parquet(os.path.join(W, "source_features.parquet")); Fr = pd.read_parquet(os.path.join(W, "ref_features.parquet"))
    MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
    tr = Fr[Fr.cls.isin(MM + ["icequake", "summit LF"])]
    S["score"] = 1 / (1 + np.exp(-fit_score(tr, S, cols, MM))); Fr["score"] = 1 / (1 + np.exp(-fit_score(tr, Fr, cols, MM)))
    jit = np.random.default_rng(1).uniform(-0.5, 0.5, len(S))         # rise time is whole seconds: spread each over its second
    x = np.log10((S.rise_near + jit).clip(0.5, 120)); y = np.log10(S.dur0_24.clip(1, 300))
    xe = np.linspace(np.log10(0.5), np.log10(120), 46); ye = np.linspace(0, np.log10(300), 46)
    ok = x.notna() & y.notna(); h, _, _ = np.histogram2d(y[ok], x[ok], [ye, xe])
    hb = np.histogram(S.score.dropna(), np.linspace(0, 1, 41))[0]
    refs = Fr[Fr.cls.isin(MM[:3] + ["icequake", "summit LF"])].dropna(subset=["rise_near", "dur0_24"])
    rng = np.random.default_rng(0)
    pts = [dict(c=c, x=round(float(np.log10(np.clip(r + rng.uniform(-0.4, 0.4), 0.5, 120))), 3), y=round(float(np.log10(np.clip(d, 1, 300))), 3), s=round(float(s), 3))
           for c, r, d, s in zip(refs.cls, refs.rise_near, refs.dur0_24, refs.score)]
    med = {c: round(float(Fr[Fr.cls == c].score.median()), 2) for c in MM[:3] + ["icequake", "summit LF"]}
    return dict(h=h.astype(int).tolist(), xe=np.round(xe, 3).tolist(), ye=np.round(ye, 3).tolist(), refs=pts, score_hist=hb.tolist(), n=int(S.score.notna().sum()),
                ref_median=med, share_hi=round(float((S.score > 0.5).mean()), 3), share_mid=round(float(((S.score > 0.3) & (S.score < 0.7)).mean()), 3))


if __name__ == "__main__":
    D = dict(map=map_data(), waves=waves(), trend=trend(), season=season(), space=space())
    json.dump(D, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"))
    print("wrote", os.path.getsize(os.path.join(OUT, "data.json")) // 1024, "KB")
    for w in D["waves"]:
        print(w["key"], w["station"], w["dist_km"], w["snr"], w["when"], w.get("infra", {}).get("station"))
    print({k: v for k, v in D["space"].items() if k in ("n", "ref_median", "share_hi", "share_mid")})
    print(D["season"]["all"]["med"], D["season"]["m1"]["med"], D["season"]["precip"])
