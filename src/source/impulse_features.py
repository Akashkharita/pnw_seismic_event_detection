"""Impulsiveness and P/S features from the raw nearest-station waveforms (7 Dec 2026).

Physics idea: a rock fall is detachment, free fall and a train of discrete impacts (sharp, spiky, high frequency);
a snow avalanche is a granular flow whose energy builds up smoothly; a glacier quake / summit LF is one rupture with a
sharp onset and P and S phases. The 8-station smoothed envelopes used so far cannot resolve single impacts, so here
the raw vertical records (full_net/wave_multi: 12-min windows, t0 - 120 s ... , 50-100 Hz) of the 3 nearest stations
with SNR >= 15 dB are used.
Per station, band-passed (BAND_HI 4-20 Hz and BAND_LO 2-8 Hz as a second design), event window = envelope above
max(2 x noise, 5% of peak) around the peak (noise = t0 - 110 ... t0 - 20 s):
  kurt        kurtosis of the band-passed trace in the event window (impulsive -> high)
  spike_frac  share of event energy in the loudest 5% of samples
  crest       peak / RMS of the envelope in the window
  n_env_pk    envelope peaks (0.1-s smoothing) with prominence >= max(4 x noise, 15% of peak), >= 0.5 s apart
  n_imp       impacts: envelope peaks (0.05-s smoothing, >= 0.3 s apart) >= 3 x their 5-s running median and >= 4 x noise
  imp_rate    n_imp per 10 s of window
  onset_jump  max of STA(0.2 s) / LTA(5 s) within 10 s before the peak (sharp onset -> high)
  dur_s       window length (s)
  p_max, s_max, sp_s   PhaseNet (seisbench, 'instance' weights; Z only, horizontals set to zero, resampled to
              100 Hz): highest P probability within onset - 3 ... + 5 s, highest S probability 0.5-20 s after that P,
              and the S - P time
Event value = median over the stations. Events: every reference group and the 765 ref-matched su in wave_multi.
  ~/miniconda3/envs/surface/bin/python src/source/impulse_features.py measure
  ~/miniconda3/envs/surface/bin/python src/source/impulse_features.py test
Out: W/audit/impulse/{stations.parquet, events.parquet, result.json}
"""
import os, sys, json, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/impulse"; WM = f"{W}/full_net/wave_multi"
BANDS = {"hi": (4.0, 20.0), "lo": (2.0, 8.0)}
NEAR, SNR_MIN = 3, 15.0
FEATS = ["kurt", "spike_frac", "crest", "n_imp", "imp_rate", "onset_jump", "dur_s", "n_env_pk"]


def _env(x, fs, sm):
    from scipy.signal import hilbert
    e = np.abs(hilbert(x)); k = max(1, int(sm * fs)); return np.convolve(e, np.ones(k) / k, "same")


def _station(x, fs, off, band):
    from scipy.signal import butter, sosfiltfilt, find_peaks
    from scipy.stats import kurtosis
    hi = min(band[1], 0.45 * fs); sos = butter(4, [band[0], hi], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, x - np.mean(x)); t = np.arange(len(y)) / fs - off
    e = _env(y, fs, 0.1); nz = (t >= -110) & (t < -20)
    if nz.sum() < fs * 30:
        return None
    noise = float(np.median(e[nz])) * 1.0 + 1e-20
    sr = (t >= -30) & (t <= 300); ip = int(np.argmax(np.where(sr, e, -np.inf))); pk = e[ip]
    snr = 20 * np.log10(pk / noise)
    if snr < SNR_MIN:
        return None
    e1 = _env(y, fs, 1.0); n1 = float(np.median(e1[nz])) + 1e-20; ip1 = int(np.argmax(np.where(sr, e1, -np.inf)))
    lev = max(2 * n1, 0.05 * e1[ip1]); a = ip1; b = ip1                # window from the 1-s envelope (does not break on spikes)
    while a > 0 and e1[a - 1] > lev:
        a -= 1
    while b < len(e1) - 1 and e1[b + 1] > lev:
        b += 1
    if b - a < int(1.0 * fs):
        return None
    seg = y[a:b + 1]; en = seg ** 2; q = np.sort(en)[::-1]
    pks, _ = find_peaks(e[a:b + 1], prominence=max(4 * noise, 0.15 * pk), distance=int(0.5 * fs))
    from scipy.ndimage import median_filter
    m5 = int(5 * fs); a0, b0 = max(0, a - m5), min(len(e), b + m5 + 1)
    ef = _env(y[a0:b0], fs, 0.05); bg = median_filter(ef, size=m5, mode="nearest")
    loc, _ = find_peaks(ef, distance=int(0.3 * fs)); loc = loc[(loc >= a - a0) & (loc <= b - a0)]
    loc = loc[(ef[loc] >= 3 * bg[loc]) & (ef[loc] >= 4 * noise)]
    dur = (b - a) / fs
    sta, lta = int(0.2 * fs), int(5 * fs); c = np.cumsum(y ** 2); r = np.full(len(y), np.nan)
    i = np.arange(lta, len(y) - sta); r[i] = ((c[i + sta] - c[i]) / sta) / ((c[i] - c[i - lta]) / lta + 1e-30)
    wnd = (t >= t[ip] - 10) & (t <= t[ip]); onset_jump = float(np.nanmax(r[wnd])) if wnd.any() else np.nan
    on = a
    while on < ip and e[on] < 3 * noise:
        on += 1
    return dict(snr_db=float(snr), kurt=float(kurtosis(seg)), spike_frac=float(q[:max(1, len(q) // 20)].sum() / q.sum()),
                crest=float(pk / np.sqrt(np.mean(e[a:b + 1] ** 2))), n_env_pk=int(len(pks)), n_imp=int(len(loc)), imp_rate=float(10 * len(loc) / dur),
                onset_jump=onset_jump, dur_s=float(dur), t_on=float(t[on]), t_pk=float(t[ip]))


_PN = None


def _phasenet(x, fs, t_on, off):
    global _PN
    import torch, obspy, seisbench.models as sbm
    if _PN is None:
        torch.set_num_threads(2); _PN = sbm.PhaseNet.from_pretrained("instance"); _PN.eval()
    tr = obspy.Trace(np.asarray(x, np.float32), header=dict(sampling_rate=fs, channel="HHZ", station="X", network="XX"))
    if fs != 100.0:
        tr.resample(100.0)
    st = obspy.Stream([tr] + [obspy.Trace(np.zeros(tr.stats.npts, np.float32), header=dict(sampling_rate=100.0, channel=f"HH{c}", station="X", network="XX")) for c in "NE"])
    ann = _PN.annotate(st); g = {a.stats.channel.split("_")[-1]: a for a in ann}
    if "P" not in g or "S" not in g:
        return dict(p_max=np.nan, s_max=np.nan, sp_s=np.nan)
    P, S = g["P"], g["S"]; tp = P.times() + (P.stats.starttime - tr.stats.starttime) - off; ts = S.times() + (S.stats.starttime - tr.stats.starttime) - off
    m = (tp >= t_on - 3) & (tp <= t_on + 5)
    if not m.any():
        return dict(p_max=np.nan, s_max=np.nan, sp_s=np.nan)
    i = np.argmax(np.where(m, P.data, -1)); tpk = tp[i]; ms = (ts >= tpk + 0.5) & (ts <= tpk + 20)
    j = np.argmax(np.where(ms, S.data, -1)) if ms.any() else None
    return dict(p_max=float(P.data[i]), s_max=float(S.data[j]) if j is not None else np.nan, sp_s=float(ts[j] - tpk) if j is not None else np.nan)


def one(r):
    p = os.path.join(WM, f"{r['id']}.npz")
    if not os.path.exists(p):
        return []
    z = np.load(p, allow_pickle=True); off = (pd.Timestamp(r["t0"]) - pd.Timestamp(str(z["start"]))).total_seconds(); out = []
    order = np.argsort(z["dist"]); used = 0
    for i in order:
        if used >= NEAR:
            break
        if not str(z["channel"][i]).endswith("Z"):
            continue
        x = np.asarray(z["data"][i], float); fs = float(z["fs"][i])
        if len(x) < (off + 120) * fs or np.allclose(x, 0):
            continue
        rows = {}
        for bn, band in BANDS.items():
            s = _station(x, fs, off, band)
            if s is not None:
                rows[bn] = s
        if "hi" not in rows:
            continue
        rec = dict(id=r["id"], group=r["group"], sta=str(z["stations"][i]), d_km=float(z["dist"][i]))
        for bn, s in rows.items():
            rec.update({f"{k}_{bn}": v for k, v in s.items()})
        try:
            rec.update(_phasenet(x, fs, rows["hi"]["t_on"], off))
        except Exception:
            rec.update(dict(p_max=np.nan, s_max=np.nan, sp_s=np.nan))
        out.append(rec); used += 1
    return out


def measure():
    from multiprocessing import Pool
    os.makedirs(O, exist_ok=True)
    E = pd.read_csv(f"{W}/env_store/events.csv"); E = E[E.group != "noise"]
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(one, E.to_dict("records"), chunksize=4) for x in y])
    S.to_parquet(f"{O}/stations.parquet", index=False)
    num = [c for c in S.columns if c not in ("id", "group", "sta")]
    V = S.groupby(["id", "group"])[num].median().reset_index(); V["n_sta"] = S.groupby("id").size().reindex(V.id).values
    V.to_parquet(f"{O}/events.parquet", index=False); print(V.group.value_counts().to_dict(), "MEASURE_DONE", flush=True)


def test():
    from sklearn.metrics import roc_auc_score
    V = pd.read_parquet(f"{O}/events.parquet"); E = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0", "source"])
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet", columns=["id", "rise_bb_r", "dur_e_bb_r"])
    V = V.merge(E, on="id", how="left").merge(R, on="id", how="left")
    V["winter"] = pd.to_datetime(V.t0, utc=True, format="ISO8601").dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    cls = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche",
           "debris flow": "flow other", "Nisqually 2011": "rock-ice aval", "su": "su"}
    V["c"] = V.group.map(cls); rng = np.random.default_rng(0)
    cols = [f"{f}_{b}" for b in BANDS for f in FEATS] + ["p_max", "s_max", "sp_s"]
    res = dict(n=V.c.value_counts().to_dict(), medians=V.groupby("c")[cols + ["rise_bb_r", "dur_e_bb_r"]].median().round(3).to_dict(orient="index"))

    def auc_p(a, b, f, strata=None):
        d = V[V.c.isin([a, b])].dropna(subset=[f]); y = (d.c == b).astype(int).values; x = d[f].values
        if len(set(y)) < 2:
            return None
        obs = roc_auc_score(y, x)
        if strata is None:
            null = [roc_auc_score(rng.permutation(y), x) for _ in range(2000)]
        else:
            st = d[strata].values; null = []
            for _ in range(2000):
                yp = y.copy()
                for s in np.unique(st):
                    m = st == s; yp[m] = rng.permutation(yp[m])
                null.append(roc_auc_score(yp, x))
        return [round(float(obs), 3), round(float((np.abs(np.array(null) - 0.5) >= abs(obs - 0.5)).mean()), 4), int((y == 0).sum()), int(y.sum())]
    res["auc"] = {}
    for a, b in (("quake", "fall"), ("fall", "avalanche"), ("quake", "avalanche")):
        res["auc"][f"{a}|{b}"] = {f: auc_p(a, b, f) for f in cols + ["rise_bb_r"]}
    res["auc_season_strat"] = {"fall|avalanche": {f: auc_p("fall", "avalanche", f, "winter") for f in cols}}
    res["fall_by_season"] = V[V.c == "fall"].groupby("winter")[cols].median().round(3).to_dict(orient="index")
    res["fall_season_n"] = V[V.c == "fall"].winter.value_counts().to_dict()
    res["corr_with_rise"] = V[V.c != "su"][cols + ["rise_bb_r", "dur_e_bb_r"]].corr(method="spearman")[["rise_bb_r", "dur_e_bb_r"]].round(2).to_dict()
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("TEST_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["measure", "test"]); a = ap.parse_args()
    measure() if a.step == "measure" else test()
