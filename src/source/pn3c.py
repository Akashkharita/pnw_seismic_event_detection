"""PhaseNet P/S on true three-component records (7 Dec 2026), replacing the Z-only run of impulse_features.py.

Per event and station in full_net/wave3c (window t0 - 60 ... t0 + 240 s): band 2-20 Hz envelope (0.1 s) onset = first
sample before the peak above 3 x noise (noise -55 ... -10 s; SNR >= 15 dB required); PhaseNet ('instance' and 'stead'
weights, ZNE = Z, H2, H1 resampled to 100 Hz):
  p_max   highest P probability within onset - 3 ... + 5 s
  s_max   highest S probability 0.5 ... 20 s after that P
  sp_s    S - P time;  ps_both = min(p_max, s_max) (an earthquake-like P and S pair)
  pz      the same p_max with the horizontals set to zero (to compare with the Z-only run)
Event value = median over stations. Test: medians and AUCs per class pair (quake = icequake + summit LF, fall = rock +
ice fall, avalanche = snow avalanche), season-stratified permutation for fall vs avalanche, winter only, per label source.
  ~/miniconda3/envs/surface/bin/python src/source/pn3c.py
Out: W/audit/impulse/{pn3c_stations.parquet, pn3c_events.parquet, pn3c_result.json}
"""
import os, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; I3 = f"{W}/full_net/wave3c"; O = f"{W}/audit/impulse"; PRE = 60.0
_M = {}


def _model(w):
    import torch, seisbench.models as sbm
    if w not in _M:
        torch.set_num_threads(1); _M[w] = sbm.PhaseNet.from_pretrained(w); _M[w].eval()
    return _M[w]


def _onset(z, fs):
    from scipy.signal import butter, sosfiltfilt, hilbert
    sos = butter(4, [2.0, min(20.0, 0.45 * fs)], btype="band", fs=fs, output="sos"); y = sosfiltfilt(sos, z - z.mean())
    e = np.convolve(np.abs(hilbert(y)), np.ones(max(1, int(0.1 * fs))) / max(1, int(0.1 * fs)), "same"); t = np.arange(len(y)) / fs - PRE
    nz = (t >= -55) & (t < -10); noise = float(np.median(e[nz])) + 1e-20; sr = (t >= -30) & (t <= 200)
    ip = int(np.argmax(np.where(sr, e, -np.inf)))
    if 20 * np.log10(e[ip] / noise) < 15:
        return None
    on = ip
    while on > 0 and e[on - 1] > 3 * noise:
        on -= 1
    return float(t[on]), float(20 * np.log10(e[ip] / noise))


def _pn(data, fs, t_on, w, zero_h=False):
    import obspy
    trs = []
    for k, c in zip([0, 2, 1], "ZNE"):
        x = data[k].astype(np.float32) if not (zero_h and c != "Z") else np.zeros(data.shape[1], np.float32)
        trs.append(obspy.Trace(x, header=dict(sampling_rate=fs, channel=f"HH{c}", station="X", network="XX")))
    st = obspy.Stream(trs)
    if fs != 100.0:
        st.resample(100.0)
    ann = _model(w).annotate(st); g = {a.stats.channel.split("_")[-1]: a for a in ann}
    P, S = g["P"], g["S"]; t0 = st[0].stats.starttime
    tp = P.times() + (P.stats.starttime - t0) - PRE; ts = S.times() + (S.stats.starttime - t0) - PRE
    m = (tp >= t_on - 3) & (tp <= t_on + 5)
    if not m.any():
        return np.nan, np.nan, np.nan
    i = int(np.argmax(np.where(m, P.data, -1))); ms = (ts >= tp[i] + 0.5) & (ts <= tp[i] + 20)
    if not ms.any():
        return float(P.data[i]), np.nan, np.nan
    j = int(np.argmax(np.where(ms, S.data, -1))); return float(P.data[i]), float(S.data[j]), float(ts[j] - tp[i])


def one(eid):
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return []
    sites = np.load(p, allow_pickle=True)["sites"][0]; out = []
    for sta, s in sites.items():
        o = _onset(s["data"][0].astype(float), s["fs"])
        if o is None:
            continue
        r = dict(id=eid, sta=sta, d_km=s["d_km"], t_on=o[0], snr_db=o[1])
        for w in ("instance", "stead"):
            r[f"p_max_{w}"], r[f"s_max_{w}"], r[f"sp_s_{w}"] = _pn(s["data"], s["fs"], o[0], w)
        r["pz_instance"] = _pn(s["data"], s["fs"], o[0], "instance", zero_h=True)[0]
        out.append(r)
    return out


def main():
    E = pd.read_csv(f"{W}/env_store/events.csv"); ids = [i for i in E.id if os.path.exists(f"{I3}/{i}.npz")]
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(one, ids, chunksize=4) for x in y])
    S.to_parquet(f"{O}/pn3c_stations.parquet", index=False)
    num = [c for c in S.columns if c not in ("id", "sta")]
    V = S.groupby("id")[num].median().reset_index().merge(E[["id", "group", "t0", "source"]], on="id")
    for w in ("instance", "stead"):
        V[f"ps_both_{w}"] = V[[f"p_max_{w}", f"s_max_{w}"]].min(1)
    V["winter"] = pd.to_datetime(V.t0, utc=True, format="ISO8601").dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    V["c"] = V.group.map({"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche",
                          "debris flow": "debris", "Nisqually 2011": "rock-ice aval", "su": "su"})
    V.to_parquet(f"{O}/pn3c_events.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); cols = [c for c in V.columns if c.startswith(("p_max", "s_max", "sp_s", "ps_both", "pz"))]
    res = dict(n=V.c.value_counts().to_dict(), medians=V.groupby("c")[cols].median().round(3).to_dict(orient="index"), auc={})

    def ap(a, b, f, strata=None):
        d = V[V.c.isin([a, b])].dropna(subset=[f]); y = (d.c == b).astype(int).values; x = d[f].values
        if len(set(y)) < 2:
            return None
        o = roc_auc_score(y, x); null = []
        for _ in range(2000):
            yp = y.copy()
            if strata is None:
                yp = rng.permutation(yp)
            else:
                for s in np.unique(d[strata]):
                    m = d[strata].values == s; yp[m] = rng.permutation(yp[m])
            null.append(roc_auc_score(yp, x))
        return [round(float(o), 3), round(float((np.abs(np.array(null) - 0.5) >= abs(o - 0.5)).mean()), 4), int((y == 0).sum()), int(y.sum())]
    for a, b in (("quake", "fall"), ("fall", "avalanche"), ("quake", "avalanche")):
        res["auc"][f"{a}|{b}"] = {f: ap(a, b, f) for f in cols}
    res["auc"]["fall|avalanche season-strat"] = {f: ap("fall", "avalanche", f, "winter") for f in cols}
    fa = V[V.c.isin(["fall", "avalanche"])]
    res["winter_only"] = fa[fa.winter == 1].groupby("c")[cols].median().round(3).to_dict(orient="index")
    res["winter_n"] = fa[fa.winter == 1].c.value_counts().to_dict()
    res["by_source"] = fa.groupby(["source", "c"])[["p_max_instance", "p_max_stead", "s_max_instance"]].median().round(3).reset_index().to_dict(orient="records")
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(f"{O}/pn3c_result.json", "w"), indent=1, default=str); print("PN3C_DONE", flush=True)


if __name__ == "__main__":
    main()
