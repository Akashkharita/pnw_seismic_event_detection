"""Horizontal-to-vertical energy ratio (H/V) of the event signal, from the 3-component records (7 Dec 2026).

Physics: a glacier quake radiates body waves (P strongest on the vertical at first, then S on the horizontals); a surface
source (fall, avalanche) excites mostly surface waves. H/V of the event energy should differ, but H/V is also a strong
site property, so three designs are kept:
  raw     10 log10( (E_H1 + E_H2) / 2 / E_Z ) per band
  noise   raw minus the same ratio of the pre-event noise (t0 - 55 ... - 10 s)  (ambient HVSR as the site term)
  sta     raw minus the station's median raw over all events (station term)
Bands 1-2, 2-4, 4-8, 8-16 Hz (capped at 0.45 fs); windows from the 2-20 Hz Z envelope (pn3c._onset): 'early' =
onset ... onset + 2 s, 'event' = onset ... end of the 1-s envelope above max(2 x noise, 5% of peak) (max 120 s).
Event value = median over stations (SNR >= 15 dB). Test: share of variance by event vs station (OLS, as physics_lab),
class medians, pairwise AUC with permutation p, season-stratified fall vs avalanche, SNR >= 35 dB subset.
  ~/miniconda3/envs/surface/bin/python src/source/hv_features.py
Out: W/audit/impulse/{hv_stations.parquet, hv_events.parquet, hv_result.json}
"""
import os, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; I3 = f"{W}/full_net/wave3c"; O = f"{W}/audit/impulse"; PRE = 60.0
BANDS = {"12": (1.0, 2.0), "24": (2.0, 4.0), "48": (4.0, 8.0), "816": (8.0, 16.0)}


def _bp(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    hi = min(hi, 0.45 * fs)
    if hi <= lo * 1.2:
        return None
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x - x.mean())


def one(eid):
    from scipy.signal import hilbert
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return []
    sites = np.load(p, allow_pickle=True)["sites"][0]; out = []
    for sta, s in sites.items():
        D = s["data"].astype(float); fs = s["fs"]; t = np.arange(D.shape[1]) / fs - PRE
        z = _bp(D[0], fs, 2.0, 20.0); e = np.convolve(np.abs(hilbert(z)), np.ones(int(fs)) / int(fs), "same")
        e01 = np.convolve(np.abs(hilbert(z)), np.ones(max(1, int(0.1 * fs))) / max(1, int(0.1 * fs)), "same")
        nz = (t >= -55) & (t < -10); n1 = float(np.median(e[nz])) + 1e-20; n01 = float(np.median(e01[nz])) + 1e-20
        sr = (t >= -30) & (t <= 200); ip = int(np.argmax(np.where(sr, e01, -np.inf))); snr = 20 * np.log10(e01[ip] / n01)
        if snr < 15:
            continue
        on = ip
        while on > 0 and e01[on - 1] > 3 * n01:
            on -= 1
        lev = max(2 * n1, 0.05 * e[ip]); b = ip
        while b < len(e) - 1 and e[b + 1] > lev and (b - on) < 120 * fs:
            b += 1
        r = dict(id=eid, sta=sta, d_km=s["d_km"], snr_db=float(snr), dur_win=float((b - on) / fs))
        for bn, (lo, hi) in BANDS.items():
            f = [_bp(D[k], fs, lo, hi) for k in range(3)]
            if f[0] is None:
                continue
            E = lambda m: [float(np.sum(x[m] ** 2)) for x in f]
            for wn, m in (("early", (np.arange(len(t)) >= on) & (np.arange(len(t)) < on + int(2 * fs))), ("event", (np.arange(len(t)) >= on) & (np.arange(len(t)) <= b)), ("noise", nz)):
                ez, e1, e2 = E(m); r[f"hv_{wn}_{bn}"] = 10 * np.log10(((e1 + e2) / 2 + 1e-30) / (ez + 1e-30))
            r[f"hvn_event_{bn}"] = r[f"hv_event_{bn}"] - r[f"hv_noise_{bn}"]; r[f"hvn_early_{bn}"] = r[f"hv_early_{bn}"] - r[f"hv_noise_{bn}"]
        out.append(r)
    return out


def main():
    E = pd.read_csv(f"{W}/env_store/events.csv"); ids = [i for i in E.id if os.path.exists(f"{I3}/{i}.npz")]
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(one, ids, chunksize=4) for x in y])
    raw = [c for c in S.columns if c.startswith("hv_event_") or c.startswith("hv_early_")]
    for c in raw:
        S[c.replace("hv_", "hvs_")] = S[c] - S.groupby("sta")[c].transform("median")
    S = S.merge(E[["id", "group"]], on="id"); S.to_parquet(f"{O}/hv_stations.parquet", index=False)
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    var = {}
    for c in ["hv_event_24", "hv_event_48", "hv_early_48", "hvn_event_48"]:
        d = S[(S.group == "su") | S.group.isin(["icequake", "summit LF"])].dropna(subset=[c]); n = d.groupby("id").size(); d = d[d.id.isin(n[n >= 2].index)]
        a = anova_lm(smf.ols(f"{c} ~ C(id) + C(sta)", d).fit(), typ=2); tot = a.sum_sq.sum()
        var[c] = dict(event=round(float(a.sum_sq["C(id)"] / tot), 3), station=round(float(a.sum_sq["C(sta)"] / tot), 3))
    cols = [c for c in S.columns if c.startswith(("hv_event", "hv_early", "hvn_", "hvs_"))]
    V = S.groupby(["id", "group"])[cols + ["snr_db"]].median().reset_index()
    T = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0"]); V = V.merge(T, on="id")
    V["winter"] = pd.to_datetime(V.t0, utc=True, format="ISO8601").dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    V["c"] = V.group.map({"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche",
                          "debris flow": "debris", "Nisqually 2011": "rock-ice aval", "su": "su"})
    V.to_parquet(f"{O}/hv_events.parquet", index=False)
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)

    def ap(D, a, b, f, strata=None):
        d = D[D.c.isin([a, b])].dropna(subset=[f]); y = (d.c == b).astype(int).values; x = d[f].values
        if len(set(y)) < 2:
            return None
        o = roc_auc_score(y, x); null = []
        for _ in range(1000):
            yp = y.copy()
            if strata is None:
                yp = rng.permutation(yp)
            else:
                for s_ in np.unique(d[strata]):
                    m = d[strata].values == s_; yp[m] = rng.permutation(yp[m])
            null.append(roc_auc_score(yp, x))
        return [round(float(o), 3), round(float((np.abs(np.array(null) - 0.5) >= abs(o - 0.5)).mean()), 4)]
    res = dict(variance_share=var, n=V.c.value_counts().to_dict(), medians=V.groupby("c")[cols].median().round(2).to_dict(orient="index"), auc={})
    for a, b in (("quake", "fall"), ("fall", "avalanche"), ("quake", "avalanche")):
        res["auc"][f"{a}|{b}"] = {f: ap(V, a, b, f) for f in cols}
    res["auc"]["fall|avalanche season-strat"] = {f: ap(V, "fall", "avalanche", f, "winter") for f in cols}
    Vh = V[V.snr_db >= 35]; res["auc_snr35"] = {f"{a}|{b}": {f: ap(Vh, a, b, f) for f in cols} for a, b in (("quake", "fall"), ("fall", "avalanche"), ("quake", "avalanche"))}
    best = {}
    for k, d in res["auc"].items():
        best[k] = sorted([(f, v) for f, v in d.items() if v], key=lambda z: -abs(z[1][0] - 0.5))[:5]
    res["best"] = best
    for k in ("variance_share", "n", "best"):
        print(k, json.dumps(res[k], default=str), flush=True)
    json.dump(res, open(f"{O}/hv_result.json", "w"), indent=1, default=str); print("HV_DONE", flush=True)


if __name__ == "__main__":
    main()
