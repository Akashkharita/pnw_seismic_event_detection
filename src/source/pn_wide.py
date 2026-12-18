"""PhaseNet P probability without trusting the onset pick (8 Dec 2026).

The p0 gallery showed the pn3c onset (walk back from the peak until the 0.1-s envelope < 3 x noise) often lands inside
the signal for slowly growing events, or on another event far from the catalog time, and PhaseNet was read only within
onset - 3 ... + 5 s. Here, per station: 1-s 2-20 Hz envelope, noise -55 ... -10 s, peak within -30 ... 120 s (SNR >= 15 dB),
first arrival = first sample from -30 s on where the 1-s envelope exceeds 3 x noise for >= 1 s; then
  p_first  highest P probability within first - 3 ... first + 5 s
  p_wide   highest P probability anywhere within first - 3 ... peak + 2 s (if this is ~0 no part of the build-up looks like a P)
  t_first, t_peak, snr_db
Event value = median over stations. Runs on the references (env_store) and the good-SNR su sample (audit/su3d/ids.txt).
  ~/miniconda3/envs/surface/bin/python src/source/pn_wide.py
Out: W/audit/su3d/{pn_wide_stations.parquet, pn_wide.json}
"""
import os, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import pn3c
warnings.filterwarnings("ignore")
W = pn3c.W; I3 = pn3c.I3; O = f"{W}/audit/su3d"; PRE = pn3c.PRE


def _times(z, fs):
    from scipy.signal import butter, sosfiltfilt, hilbert
    y = sosfiltfilt(butter(4, [2.0, min(20.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), z - z.mean())
    n = max(1, int(fs)); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same"); t = np.arange(len(y)) / fs - PRE
    noise = float(np.median(e[(t >= -55) & (t < -10)])) + 1e-20; sr = (t >= -30) & (t <= 120)
    ip = int(np.argmax(np.where(sr, e, -np.inf))); snr = 20 * np.log10(e[ip] / noise)
    if snr < 15:
        return None
    above = (e > 3 * noise) & (t >= -30) & (t <= t[ip]); run = np.convolve(above, np.ones(n), "same") >= n - 1
    k = np.where(run)[0]
    return (float(t[k[0]]) if len(k) else float(t[ip])), float(t[ip]), float(snr)


def _ptrace(data, fs):
    import obspy
    st = obspy.Stream([obspy.Trace(data[k].astype(np.float32), header=dict(sampling_rate=fs, channel=f"HH{c}", station="X", network="XX"))
                       for k, c in zip([0, 2, 1], "ZNE")])
    if fs != 100.0:
        st.resample(100.0)
    a = [x for x in pn3c._model("instance").annotate(st) if x.stats.channel.endswith("_P")][0]
    return a.times() + (a.stats.starttime - st[0].stats.starttime) - PRE, a.data


def one(eid):
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return []
    sites = np.load(p, allow_pickle=True)["sites"][0]; out = []
    for sta, s in sites.items():
        r = _times(s["data"][0].astype(float), s["fs"])
        if r is None:
            continue
        tf, tp, snr = r; t, P = _ptrace(s["data"], s["fs"])
        a = (t >= tf - 3) & (t <= tf + 5); b = (t >= tf - 3) & (t <= tp + 2)
        out.append(dict(id=eid, sta=sta, t_first=tf, t_peak=tp, snr_db=snr, p_first=float(P[a].max()) if a.any() else np.nan,
                        p_wide=float(P[b].max()) if b.any() else np.nan))
    return out


def main():
    E = pd.read_csv(f"{W}/env_store/events.csv"); ids = [i for i in E.id if os.path.exists(f"{I3}/{i}.npz")]
    ids += [i for i in open(f"{O}/ids.txt").read().split() if os.path.exists(f"{I3}/{i}.npz")]
    p = f"{O}/pn_wide_stations.parquet"
    if not os.path.exists(p):
        with Pool(16) as pool:
            pd.DataFrame([x for y in pool.map(one, ids, chunksize=4) for x in y]).to_parquet(p, index=False)
    S = pd.read_parquet(p); V = S.groupby("id")[["t_first", "t_peak", "snr_db", "p_first", "p_wide"]].median().reset_index()
    n = S.groupby("id").agg(n=("p_wide", "size"), mx_first=("p_first", "max"), mx_wide=("p_wide", "max")).reset_index(); V = V.merge(n, on="id")
    old = pd.concat([pd.read_parquet(f"{W}/audit/impulse/pn3c_events.parquet")[["id", "p_max_instance", "snr_db", "c"]],
                     pd.read_parquet(f"{O}/pn3c.parquet")[["id", "p_max_instance", "snr_db"]].assign(c="su sample")]).drop_duplicates("id").rename(columns={"snr_db": "snr_old"})
    V = V.merge(old, on="id", how="inner"); V = V[V.snr_old >= 35]                       # same event set as the pn3c / su_3d plots
    V["strict_first"] = (V.n >= 2) & (V.mx_first < 0.1); V["strict_wide"] = (V.n >= 2) & (V.mx_wide < 0.1)
    res = {}
    for c, d in V.groupby("c"):
        res[c] = dict(n=int(len(d)), median_old=round(float(d.p_max_instance.median()), 3), median_first=round(float(d.p_first.median()), 3),
                      median_wide=round(float(d.p_wide.median()), 3), share_old_lt01=round(float((d.p_max_instance < 0.1).mean()), 3),
                      share_first_lt01=round(float((d.p_first < 0.1).mean()), 3), share_wide_lt01=round(float((d.p_wide < 0.1).mean()), 3),
                      strict_first=int(d.strict_first.sum()), strict_wide=int(d.strict_wide.sum()), n_multi=int((d.n >= 2).sum()),
                      t_first_med=round(float(d.t_first.median()), 1), rise_first_to_peak_med=round(float((d.t_peak - d.t_first).median()), 1))
    from sklearn.metrics import roc_auc_score
    fa = V[V.c.isin(["fall", "avalanche"])]; y = (fa.c == "fall").astype(int)
    res["auc_fall_higher_vs_aval"] = {f: round(float(roc_auc_score(y, fa[f])), 3) for f in ("p_max_instance", "p_first", "p_wide")}
    qa = V[V.c.isin(["quake", "avalanche"])]; y = (qa.c == "quake").astype(int)
    res["auc_quake_higher_vs_aval"] = {f: round(float(roc_auc_score(y, qa[f])), 3) for f in ("p_max_instance", "p_first", "p_wide")}
    su = V[V.c == "su sample"]; res["su_hist_wide"] = np.histogram(su.p_wide, bins=10, range=(0, 1))[0].tolist()
    res["su_hist_first"] = np.histogram(su.p_first, bins=10, range=(0, 1))[0].tolist()
    V.to_csv(f"{O}/pn_wide_events.csv", index=False)
    print(json.dumps(res, indent=1)); json.dump(res, open(f"{O}/pn_wide.json", "w"), indent=1); print("WIDE_DONE", flush=True)


if __name__ == "__main__":
    main()
