"""Source characterisation, step 2: source features from path- and site-corrected data, and two tests.

Corrected log amplitude per event, station, band (path_site.fit2 model: earthquake site terms G per station and sensor
epoch, spreading N = 0.5, attenuation K per band, no gain terms; m/s amplitudes after the full instrument response):  c = log10 A - G + N log10 R + K R, rows >= SNR_MIN dB.
Events: the clustering sample (cluster_v3, su with a catalog location) and the Rainier reference events of src/subtype
(refs.csv: ESEC / flow log rockfall, snow avalanche, ice fall, debris flow; REDPy icequakes; PNSN summit LF; plus the timed
NPS geologic-event database events of morageology.com, src/subtype/mora_check.py, since 30 Nov 2026), same
12-min windows, their own locations. A band is used for an event when >= MIN_STA stations are above SNR_MIN and at most
1/3 of its stations are under it (weak events bias the levels, path_site near_check).

Features
  src_24_12, src_48_24, src_816_48   source spectral slopes: S(band) - S(lower band), S = median c over stations
  dur0_24, dur_slope_24              2-4 Hz duration above a quarter of the peak vs distance, Theil-Sen: intercept at R = 0
                                     (duration at the source) and slope (s/km, broadening along the path)
  pk_slope_24, pk_scatter_24         2-4 Hz peak time vs distance: slope (s/km; a point source ~ 1/group velocity,
                                     a moving source differs) and the scatter about the line (s, MAD)
  site_left_24                       spread of the station leftovers c - S at 2-4 Hz (direction / heterogeneity)
  rise_near, impacts_near            at the nearest station above SNR_MIN at 2-4 Hz: 1-20 Hz 2-s RMS rise time (start =
                                     first > 2x noise before the peak, as long_features) and the number of separate bursts
                                     in the 8-16 Hz 1-s RMS envelope (peaks >= 30% of the max, >= 3 s apart, prominence)
Tests
  path       on the sample: Spearman rho of each feature with mean station distance, nearest distance, number of
             stations, event SNR (snr3), location spread and year. A source feature should not follow these (|rho| < 0.2).
  types      on the Rainier references: median per class and AUC (with 95% bootstrap) for rockfall vs snow avalanche,
             mass movements (rockfall, avalanche, ice fall, debris flow) vs icequakes, and vs summit LF; the same for the
             old clustering features spec_centroid_hz and L_dur10_s for comparison.
  ~/miniconda3/envs/surface/bin/python src/source/source_features.py [--refs-only]
Out: /data/wsd01/ak287/source/source_features.parquet (sample), ref_features.parquet, source_tests.json
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss
from scipy.stats import spearmanr, theilslopes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
F = P.F
REF_W = "/data/wsd01/ak287/subtype"
NPS_DROP = {"mora136", "mora137", "mora42b"}   # as src/subtype/rebuild_refs.py: nothing obvious on seismic (136, 137), uncertain class (42b)
MIN_STA = 4
BANDS = ["1-2", "2-4", "4-8", "8-16"]
FEATS = ["src_24_12", "src_48_24", "src_816_48", "dur0_24", "dur_slope_24", "pk_slope_24", "pk_scatter_24", "site_left_24", "rise_near", "impacts_near"]


def corrected(A, m, G):
    A = A[A.station.isin(set(G["2-4"]))].copy()
    A["G"] = [G[b].get(s, np.nan) for s, b in zip(A.station, A.band)]
    A["K"] = A.band.map({b: v["K"] for b, v in m["model"].items()})
    A["c"] = np.log10(A.amp) - A.G + P.N_SPREAD * np.log10(A.R) + A.K * A.R
    A["ok"] = A.snr_db >= P.SNR_MIN
    use = A.groupby(["id", "band"]).ok.transform(lambda o: o.sum() >= MIN_STA and (~o).mean() <= 1 / 3)
    return A[use & A.ok]


def event_feats(A):
    rows = []
    for eid, D in A.groupby("id"):
        r = dict(id=eid)
        S = D.groupby("band").c.median()
        for a, b, k in [("2-4", "1-2", "src_24_12"), ("4-8", "2-4", "src_48_24"), ("8-16", "4-8", "src_816_48")]:
            r[k] = S[a] - S[b] if a in S and b in S else np.nan
        d = D[D.band == "2-4"]
        if len(d) >= MIN_STA and np.ptp(d.R) >= 3:
            sl, ic, _, _ = theilslopes(d.dur25, d.R); r["dur0_24"], r["dur_slope_24"] = ic, sl
            sl2, ic2, _, _ = theilslopes(d.t_peak, d.R); r["pk_slope_24"] = sl2
            r["pk_scatter_24"] = float(np.median(np.abs(d.t_peak - (ic2 + sl2 * d.R))))
            r["site_left_24"] = float((d.c - S["2-4"]).std())
            r["near_sta"], r["near_R"] = d.loc[d.R.idxmin(), "sta" if "sta" in d else "station"], float(d.R.min())
        r["mean_R"], r["n_sta"] = float(D[D.band == "2-4"].R.mean()) if "2-4" in S else np.nan, int(D[D.band == "2-4"].station.nunique())
        rows.append(r)
    return pd.DataFrame(rows)


def _near(args):
    path, sta = args
    try:
        z = np.load(path, allow_pickle=True)
        i = list(z["stations"]).index(sta)
        x, fs = ss.detrend(np.asarray(z["data"][i], np.float64)), float(z["fs"][i])
        e = F._rms(ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)
        i0 = int(F.LONG_PRE - 30); nz = np.median(e[:i0]); ip = i0 + int(np.argmax(e[i0:]))
        a = ip
        while a > i0 and e[a - 1] > 2 * nz:
            a -= 1
        h = F._rms(ss.sosfiltfilt(ss.butter(4, [8, min(16, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)
        b = ip
        while b < len(e) - 1 and e[b + 1] > 2 * nz:
            b += 1
        seg = h[a:b + 1]
        pk = ss.find_peaks(seg, height=0.3 * seg.max(), distance=3, prominence=0.15 * seg.max())[0] if len(seg) > 3 else []
        return dict(rise_near=float(ip - a), impacts_near=float(max(len(pk), 1)))
    except Exception:
        return dict(rise_near=np.nan, impacts_near=np.nan)


def add_near(Fe, wdir):
    """wdir: one waveform folder, or a dict id -> folder."""
    d = (lambda i: wdir[i]) if isinstance(wdir, dict) else (lambda i: wdir)
    todo = [(os.path.join(d(i), f"{i}.npz"), s) for i, s in zip(Fe.id, Fe.near_sta)] if "near_sta" in Fe else []
    ok = [isinstance(s, str) for _, s in todo]
    with Pool(16) as p:
        res = p.map(_near, [t for t, k in zip(todo, ok) if k], chunksize=20)
    N = pd.DataFrame(res, index=Fe.index[np.array(ok)]) if res else pd.DataFrame(columns=["rise_near", "impacts_near"])
    return Fe.join(N)


def ref_rows():
    """Rainier references of refs.csv plus the timed NPS geologic-event database events (src/subtype/mora_check.py, same
    window convention, minus the three it leaves out) -> W/refs_used.csv (id, cls, lat, lon, t0, source, wdir)."""
    R = pd.read_csv(os.path.join(REF_W, "refs.csv")); R = R[R.volcano == "Rainier"].assign(wdir=os.path.join(REF_W, "wave_multi"))
    # windows re-centred on the seismic onset, events without a clear signal left out (src/source/nps_realign.py)
    M = pd.read_csv(os.path.join(REF_W, "mora", "windows_v2.csv")); M = M[~M.id.isin(NPS_DROP)]
    M = M.assign(source="NPS", wdir=os.path.join(REF_W, "mora_v2_multi"))
    M = M[[os.path.exists(os.path.join(w, f"{i}.npz")) for i, w in zip(M.id, M.wdir)]]
    R = pd.concat([R[["id", "cls", "lat", "lon", "t0", "source", "wdir"]], M[["id", "cls", "lat", "lon", "t0", "source", "wdir"]]], ignore_index=True)
    R.to_csv(os.path.join(P.W, "refs_used.csv"), index=False)
    with Pool(16) as p:
        parts = p.map(P._one, [os.path.join(w, f"{i}.npz") for i, w in zip(R.id, R.wdir)], chunksize=5)
    A = pd.DataFrame([r for rr in parts for r in rr]).merge(R[["id", "cls", "lat", "lon", "t0"]], on="id")
    st = pd.read_csv(os.path.join(P.REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    A = A.merge(st[["station", "lat", "lon"]].rename(columns={"lat": "slat", "lon": "slon"}), on="station")
    k = 111.32 * np.cos(np.radians(P.SUMMIT[0]))
    A["R"] = np.maximum(np.hypot((A.lon - A.slon) * k, (A.lat - A.slat) * 110.57), P.R_MIN)
    ch = pd.concat([P.chan_table(os.path.join(REF_W, "wave_multi"), os.path.join(P.W, "chan_refs.parquet")),
                    P.chan_table(os.path.join(REF_W, "mora_v2_multi"), os.path.join(P.W, "chan_mora_v2.parquet"))], ignore_index=True)
    A = P.add_epoch(A, ch)
    if P.USE_EPOCH:
        A["station"] = P.epoch_keys(A)
    return A, R


def auc(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return None
    f = lambda x, y: float((x[:, None] > y[None, :]).mean() + 0.5 * (x[:, None] == y[None, :]).mean())
    bs = [f(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(500)]
    return dict(auc=round(f(a, b), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], n=[len(a), len(b)])


def main():
    m = json.load(open(os.path.join(P.W, "model2.json"))); G = json.load(open(os.path.join(P.W, "eq_site.json")))["site"]
    if "--refs-only" in sys.argv:          # keep the sample features, redo only the references
        Fs = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    else:
        A = P.load(); A = A[(A.label == "su") & (A.loc_basis == "catalog")]
        Fs = add_near(event_feats(corrected(A, m, G)), os.path.join(P.CL, "wave_multi"))
        S = pd.read_csv(os.path.join(P.CL, "sample.csv"), usecols=["id", "snr3", "t0"])
        L = pd.read_parquet(os.path.join(P.W, "event_loc.parquet"))[["id", "loc_spread_km"]]
        Fs = Fs.merge(S, on="id", how="left").merge(L, on="id", how="left")
        Fs["year"] = Fs.t0.str[:4].astype(float)
        Fs.to_parquet(os.path.join(P.W, "source_features.parquet"), index=False)
    print(len(Fs), "sample su with features; coverage", Fs[FEATS].notna().mean().round(2).to_dict(), flush=True)

    path = {}
    for f in FEATS:
        path[f] = {}
        for c in ["mean_R", "near_R", "n_sta", "snr3", "loc_spread_km", "year"]:
            ok = Fs[[f, c]].dropna()
            path[f][c] = round(float(spearmanr(ok[f], ok[c])[0]), 3) if len(ok) > 100 else None
        mx = max(abs(v) for v in path[f].values() if v is not None)
        print(f"path {f:15s} max|rho| {mx:.2f}", path[f], flush=True)

    RA, R = ref_rows()
    Fr = event_feats(corrected(RA, m, G)).merge(R[["id", "cls", "source"]], on="id")
    Fr = add_near(Fr, dict(zip(R.id, R.wdir)))
    old = pd.concat([pd.read_csv(os.path.join(REF_W, f)) for f in ["features_long.csv", "mora/features.csv"] if os.path.exists(os.path.join(REF_W, f))], ignore_index=True)
    old = old.drop_duplicates("id") if len(old) else None
    if old is not None and "L_dur10_s" in old:
        Fr = Fr.merge(old[["id", "L_dur10_s"]], on="id", how="left")
    Fr.to_parquet(os.path.join(P.W, "ref_features.parquet"), index=False)
    print("references with features:", Fr.cls.value_counts().to_dict(), flush=True)
    rng = np.random.default_rng(0)
    MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
    pairs = [("rockfall vs snow avalanche", Fr.cls == "rockfall", Fr.cls == "snow avalanche"),
             ("mass movement vs icequake", Fr.cls.isin(MM), Fr.cls == "icequake"),
             ("mass movement vs summit LF", Fr.cls.isin(MM), Fr.cls == "summit LF")]
    types = dict(median={f: Fr.groupby("cls")[f].median().round(3).to_dict() for f in FEATS + (["L_dur10_s"] if "L_dur10_s" in Fr else [])}, auc={})
    for f in FEATS + (["L_dur10_s"] if "L_dur10_s" in Fr else []):
        types["auc"][f] = {name: auc(Fr.loc[a, f], Fr.loc[b, f], rng) for name, a, b in pairs}
        print(f"types {f:15s}", {k: (v["auc"], v["ci"], v["n"]) if v else None for k, v in types["auc"][f].items()}, flush=True)
    json.dump(dict(path=path, types=types, n_sample=len(Fs), n_refs=Fr.cls.value_counts().to_dict(),
                   coverage=Fs[FEATS].notna().mean().round(3).to_dict()), open(os.path.join(P.W, "source_tests.json"), "w"), indent=1)
    print("STEP2_DONE")


if __name__ == "__main__":
    main()
