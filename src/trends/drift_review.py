"""Check 2 for the sensor-stable trend: does the labeller drift over the years?

The trend counts RCS + LO2 events labelled su (sum_prob over the two v13 rows) above the LO2 completeness cut. If the
same kind of event got a lower su probability in later years (aging sensors, changed noise), fewer would be called su
and the count would drop with no change on the mountain. Two parts:

  auto:   per era, for the counted events (la_LO2 >= the completeness cut): label shares, the su probability of the
          su-labelled events, the share of close calls (score < 0.8) and of eq/px calls with su as runner-up.
  sample: a blind review set, per era N_SU events labelled su and N_OTHER labelled eq or px (seed 0), with the RCS and
          LO2 Z velocity (1-20 Hz) and spectrograms from tref-30 to +90 s. A person labels them without seeing the
          year or the model label; per era, the share of su calls that are su (precision) and of non-su calls that are
          su (missed su) shows whether the labeller drifts.

  ~/miniconda3/envs/surface/bin/python src/trends/drift_review.py auto|sample
Out: data/trends/drift_auto.txt / .json; /data/wsd01/ak287/trends/drift_review/{events.csv, fig/<code>.jpg}
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from old_trend import TR, ERAS
from old_labels import sum_prob
from pair_trend import PAIR, CACHE

OUT = "/data/wsd01/ak287/trends/drift_review"
N_SU, N_OTHER = 15, 10
T0, T1 = -30, 90


def events():
    """Counted pair events: id, day, year, era, label, score, sums, la (LO2 log amplitude), on days both are usable."""
    Q = pd.read_parquet(CACHE)
    both = Q.groupby("id").station.nunique()
    Q = Q[Q.id.isin(both[both == 2].index)]
    L = sum_prob(Q)
    L.index.name = "id"; L = L.reset_index()
    st = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    st = st[st.stations.fillna("").map(lambda x: set(PAIR) <= set(x.split(",")))]
    E = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet")[["id", "day"]]
    E = E[E.id.isin(set(st.id))].merge(L, on="id")
    E["dayt"] = pd.to_datetime(E.day); E["year"] = E.dayt.dt.year
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    u = sd[sd.usable & sd.ns.isin(PAIR)].groupby("day").ns.nunique()
    E = E[E.dayt.isin(set(u[u == 2].index))]
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp"])
    A = A[A.station.astype(str) == "UW.LO2"]
    E = E.merge(A.assign(la=np.log10(A.amp.astype(float)))[["id", "la"]], on="id", how="left")
    cut = json.load(open(os.path.join(TR, "pair_trend.json")))
    cut = cut.get("lo2_cuts", {}).get("complete", -7.22)
    E = E[E.la >= cut].copy()
    E["era"] = None
    for k, (a, b) in ERAS.items():
        E.loc[E.year.between(a, b), "era"] = k
    tot = E[["sum_eq", "sum_px", "sum_su"]].sum(1)
    E["p_su"] = E.sum_su / tot
    return E, cut


def auto():
    E, cut = events()
    T, out = [f"counted RCS+LO2 events (la_LO2 >= {cut}): {len(E)}"], {}
    for era, g in E.groupby("era"):
        su, ot = g[g.label == "su"], g[g.label != "su"]
        runner = ot[["sum_eq", "sum_px", "sum_su"]].to_numpy()
        su_second = float(((np.argsort(runner, 1)[:, -2] == 2)).mean()) if len(ot) else None
        o = dict(n=len(g), share={c: round(float((g.label == c).mean()), 3) for c in ["su", "eq", "px"]},
                 su_p_median=round(float(su.p_su.median()), 3), su_close=round(float((su.score < 0.8).mean()), 3),
                 other_close=round(float((ot.score < 0.8).mean()), 3), other_su_runner_up=round(su_second, 3),
                 other_p_su_median=round(float(ot.p_su.median()), 3))
        out[era] = o
        T.append(f"  {era}: n={o['n']} shares {o['share']} | su: median p_su {o['su_p_median']}, close calls {o['su_close']} | "
                 f"eq/px: close calls {o['other_close']}, su runner-up {o['other_su_runner_up']}, median p_su {o['other_p_su_median']}")
    open(os.path.join(TR, "drift_auto.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "drift_auto.json"), "w"), indent=1)
    print("\n".join(T))


def fig(r):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scipy.signal as ss
    import relabel_stream as RS
    from event_net import PRE, FS
    f = os.path.join(OUT, "fig", r["code"] + ".jpg")
    if os.path.exists(f):
        return r["code"], True
    ev = pd.read_csv(f"/data/wsd01/ak287/relabel/days/{r['day']}/events.csv").set_index("id").loc[r["id"]]
    t = RS.utc(ev.tref)
    SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
    fg, ax = plt.subplots(4, 1, figsize=(9, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.8, 1, 0.8], hspace=0.08))
    ok = 0
    for i, ns in enumerate(["UW.RCS", "UW.LO2"]):
        try:
            raw = RS.read_station(ns, r["day"])
            s = RS.station_arrays(RS.window(raw, t - PRE - 20, t + 170 + 20), t)
        except Exception:
            s = None
        a, b = ax[2 * i], ax[2 * i + 1]
        if s is None:
            a.text(0.5, 0.5, f"{ns}: no data", transform=a.transAxes, ha="center"); continue
        vz = ss.sosfiltfilt(SOS, s[1][2].astype(np.float64) * s[2])
        w = vz[(PRE + T0) * FS:(PRE + T1) * FS]
        tt = np.arange(len(w)) / FS + T0
        a.plot(tt, w / (np.abs(w).max() + 1e-30), lw=0.5, color="k")
        a.set_ylim(-1.05, 1.05); a.set_yticks([]); a.text(0.005, 0.93, ns + " Z, 1-20 Hz", transform=a.transAxes, va="top", fontsize=8)
        fr, ts, Sx = ss.spectrogram(vz[(PRE + T0) * FS:(PRE + T1) * FS], fs=FS, nperseg=128, noverlap=112)
        b.pcolormesh(ts + T0, fr, 10 * np.log10(Sx + 1e-30), shading="auto", cmap="magma",
                     vmin=np.percentile(10 * np.log10(Sx + 1e-30), 30), vmax=np.percentile(10 * np.log10(Sx + 1e-30), 99.5))
        b.set_ylim(1, 25); b.set_ylabel("Hz", fontsize=7); b.tick_params(labelsize=7)
        ok += 1
    ax[-1].set_xlabel("seconds from event time", fontsize=8); ax[-1].set_xlim(T0, T1)
    fg.savefig(f, dpi=85, bbox_inches="tight", pil_kwargs=dict(quality=70)); plt.close(fg)
    return r["code"], ok == 2


def sample():
    E, cut = events()
    rng = np.random.default_rng(0)
    rows = []
    for era, g in E.groupby("era"):
        su, ot = g[g.label == "su"], g[g.label.isin(["eq", "px"])]
        for grp, n in [(su, N_SU + 4), (ot, N_OTHER + 3)]:              # a few spares for events without data
            rows.append(grp.iloc[rng.choice(len(grp), n, replace=False)])
    S = pd.concat(rows, ignore_index=True)
    S = S.iloc[rng.permutation(len(S))].reset_index(drop=True)
    S["code"] = [f"E{i + 1:03d}" for i in range(len(S))]
    os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
    with Pool(12) as p:
        res = dict(p.map(fig, S[["code", "id", "day"]].to_dict("records")))
    S["fig_ok"] = S.code.map(res)
    keep = []
    for (era, su), g in S.groupby(["era", S.label == "su"]):
        keep.append(g[g.fig_ok].head(N_SU if su else N_OTHER))
    K = pd.concat(keep).sort_values("code")
    cols = ["code", "id", "day", "year", "era", "label", "score", "p_su", "la"]
    S[cols + ["fig_ok"]].to_csv(os.path.join(OUT, "all_drawn.csv"), index=False)
    K[cols].to_csv(os.path.join(OUT, "events.csv"), index=False)
    print(K.groupby(["era", K.label == "su"]).size())


if __name__ == "__main__":
    {"auto": auto, "sample": sample}[sys.argv[1]]()
