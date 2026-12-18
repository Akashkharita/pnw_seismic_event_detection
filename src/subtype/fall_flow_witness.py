"""Rockfall vs avalanche with three independent witnesses (10 Dec 2026).

W0 excess duration: log10 duration (dur_e_bb_r, path-corrected) minus what an event of that size, distance, SNR and
   station count usually lasts (OLS with splines). Physics: a flow (avalanche) runs down a long path, so at equal size it
   lasts longer than a fall. Rainier refs: rockfalls are bigger AND shorter, so size adjustment should widen the gap.
W1 infrasound: heard su (rule fired, 2020+, arrays sensitive >= 0.5) are rock/ice falls (snow avalanche refs 0/13 heard).
W2 snow: a snow avalanche needs loose snow. Fresh-snow times (Nov-Apr, ERA5 snowfall in the last 72 h in the top
   quarter of the same calendar window: snow72_p >= 0.75) vs snow-free summer times (Jul-Sep, no snowfall in 72 h).
   Noise check: windy (wind24_p >= 0.9) vs calm summer times -- wind adds noise but makes no summer avalanches.
None of the witnesses is built from the others. If excess duration is lower when heard and higher after fresh snow,
and the windy-summer noise check stays flat, excess duration identifies flows.

A. Refs (Rainier, gallery groups): LOO logistic AUC rockfall vs snow avalanche, log duration alone vs + size.
B. Catalog (physics_catalog sample, 33k su): excess duration by witness; long-tail share (excess > +0.2, ~1.6x longer).

  ~/miniconda3/envs/surface/bin/python src/subtype/fall_flow_witness.py
Out: /data/wsd01/ak287/subtype/fall_flow_witness/{events.parquet, summary.txt, witness.png}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from decay_shape import loo_auc, auc                               # noqa: E402

O = "/data/wsd01/ak287/subtype/fall_flow_witness"
GAL = os.path.join(HERE, "..", "..", "dashboard", "ref_gallery", "data.js")
PC = "/data/wsd01/ak287/source/epoch/physics_catalog/events.parquet"
CC = "/data/wsd01/ak287/source/epoch/catalog_columns.parquet"
TAIL, NB = 0.2, 1000
RNG = np.random.default_rng(1)


def refs(out):
    E = pd.DataFrame(json.loads(open(GAL).read()[len("window.REF="):-1])["events"])
    r = E[(E.region == "Rainier") & E.group.isin(["rockfall", "snow avalanche"])].dropna(subset=["dur_e_bb_r", "size"])
    y = (r.group == "snow avalanche").to_numpy(int); ld = np.log10(r.dur_e_bb_r.to_numpy())
    out.append(f"A. Rainier refs: rockfall {int((1 - y).sum())}, snow avalanche {int(y.sum())}")
    out.append("   median size (log amp) rock {:.2f} aval {:.2f}; duration rock {:.1f} s aval {:.1f} s".format(
        r[r.group == "rockfall"]["size"].median(), r[r.group == "snow avalanche"]["size"].median(),
        r[r.group == "rockfall"].dur_e_bb_r.median(), r[r.group == "snow avalanche"].dur_e_bb_r.median()))
    out.append(f"   LOO AUC: log duration {loo_auc(ld[:, None], y):.2f}; + size {loo_auc(np.c_[ld, r['size']], y):.2f}; "
               f"+ size + distance {loo_auc(np.c_[ld, r['size'], r.d_near], y):.2f}; size alone {loo_auc(r[['size']].to_numpy(), y):.2f}")
    b = np.polyfit(r["size"], ld, 1); ex = ld - np.polyval(b, r["size"])
    out.append(f"   size-adjusted duration AUC (aval > rock): {auc(ex[y == 1], ex[y == 0])[0]:.2f} (raw duration {auc(ld[y == 1], ld[y == 0])[0]:.2f})")


def catalog():
    P = pd.read_parquet(PC)
    W = pd.read_parquet(CC, columns=["id", "snow72", "snow72_p", "rain72_p", "wind24_p", "tmax24_p", "storm_now", "after_new_snow"])
    P = P.merge(W, on="id", how="left").dropna(subset=["dur_e_bb_r", "M", "d_summit_km", "snr_db"])
    P["ld"] = np.log10(P.dur_e_bb_r)
    f = smf.ols("ld ~ bs(M, df=5) + bs(d_summit_km, df=4) + snr_db + C(n_sta)", P).fit()
    P["ex"] = f.resid; P["r2"] = f.rsquared
    t = pd.to_datetime(P.t, utc=True).dt.tz_convert("America/Los_Angeles"); P["mo"] = t.dt.month
    win = P.mo.isin([11, 12, 1, 2, 3, 4]); summ = P.mo.isin([7, 8, 9])
    P["w_heard"] = np.where(P.fire.notna() & (P.sens >= 0.5), np.where(P.fire == 1, "heard", "silent"), None)
    P["w_snow"] = np.where(win & (P.snow72_p >= 0.75) & (P.snow72 > 0), "fresh snow (winter)",
                  np.where(summ & (P.snow72 == 0), "no snow (summer)", None))
    P["w_wind"] = np.where(summ & (P.snow72 == 0), np.where(P.wind24_p >= 0.9, "windy summer", np.where(P.wind24_p <= 0.5, "calm summer", None)), None)
    return P


def compare(P, col, a, b, out):
    x, y = P[P[col] == a], P[P[col] == b]
    d = x.ex.median() - y.ex.median(); ta, tb = (x.ex > TAIL).mean(), (y.ex > TAIL).mean()
    # day-block bootstrap
    day = pd.to_datetime(P.t, utc=True).dt.floor("D"); P = P.assign(day=day)
    gx, gy = [g.ex.to_numpy() for _, g in P[P[col] == a].groupby("day")], [g.ex.to_numpy() for _, g in P[P[col] == b].groupby("day")]
    bs, bt = [], []
    for _ in range(NB):
        ex = np.concatenate([gx[i] for i in RNG.integers(0, len(gx), len(gx))]); ey = np.concatenate([gy[i] for i in RNG.integers(0, len(gy), len(gy))])
        bs.append(np.median(ex) - np.median(ey)); bt.append((ex > TAIL).mean() / max((ey > TAIL).mean(), 1e-9))
    lo, hi = np.percentile(bs, [2.5, 97.5]); rlo, rhi = np.percentile(bt, [2.5, 97.5])
    out.append(f"   {a} (n {len(x)}) vs {b} (n {len(y)}): median excess {d:+.3f} [{lo:+.3f},{hi:+.3f}] log10 "
               f"(x{10 ** d:.2f}); long-tail share {ta:.1%} vs {tb:.1%}, ratio {ta / max(tb, 1e-9):.2f} [{rlo:.2f},{rhi:.2f}]")
    return dict(a=a, b=b, d=d, lo=lo, hi=hi, ta=ta, tb=tb, rlo=rlo, rhi=rhi)


def main():
    os.makedirs(O, exist_ok=True); out = []
    refs(out)
    P = catalog(); out.append(f"\nB. Catalog sample: {len(P)} su; size/distance/SNR/n_sta explain R2 {P.r2.iloc[0]:.2f} of log duration")
    R = {}
    out.append(" W1 infrasound (2020+, sens >= 0.5); expect heard SHORTER:"); R["heard"] = compare(P, "w_heard", "heard", "silent", out)
    out.append(" W2 snow; expect fresh snow LONGER:"); R["snow"] = compare(P, "w_snow", "fresh snow (winter)", "no snow (summer)", out)
    out.append(" noise check; expect ~0:"); R["wind"] = compare(P, "w_wind", "windy summer", "calm summer", out)
    # does the snow effect hold within elevation bands (avalanche-prone vs summit ice)?
    out.append(" W2 by elevation band:")
    for lo, hi in [(0, 2.5), (2.5, 3.2), (3.2, 5)]:
        Q = P[(P.surf_elev_km >= lo) & (P.surf_elev_km < hi)]
        R[f"snow_{lo}"] = compare(Q, "w_snow", "fresh snow (winter)", "no snow (summer)", out)
    # both witnesses at once: heard + snow cells
    Q = P[P.w_heard.notna()]
    out.append(" W1 x season (2020+): long-tail share")
    for s, m in [("winter Nov-Apr", Q.mo.isin([11, 12, 1, 2, 3, 4])), ("summer Jul-Sep", Q.mo.isin([7, 8, 9]))]:
        for h in ("heard", "silent"):
            z = Q[m & (Q.w_heard == h)]; out.append(f"   {s:15s} {h:6s} n {len(z):5d}  median excess {z.ex.median():+.3f}  tail {(z.ex > TAIL).mean():.1%}")
    P[["id", "t", "M", "d_summit_km", "surf_elev_km", "dur_e_bb_r", "ex", "w_heard", "w_snow", "w_wind", "mo", "fire"]].to_parquet(os.path.join(O, "events.parquet"))
    open(os.path.join(O, "summary.txt"), "w").write("\n".join(out) + "\n"); json.dump(R, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    plot(P); print("\n".join(out)); print("WITNESS_DONE")


def plot(P):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4)); bins = np.linspace(-0.6, 0.9, 61)
    for k, (col, pairs) in enumerate([("w_heard", [("heard", "#b45309"), ("silent", "#1d4ed8")]),
                                      ("w_snow", [("fresh snow (winter)", "#1d4ed8"), ("no snow (summer)", "#b45309")]),
                                      ("w_wind", [("windy summer", "#6b7280"), ("calm summer", "#111827")])]):
        for g, c in pairs:
            ax[k].hist(P[P[col] == g].ex, bins, density=True, histtype="step", lw=2, color=c, label=f"{g} ({(P[col] == g).sum()})")
        ax[k].axvline(TAIL, c="k", ls=":", lw=.8); ax[k].set_yscale("log"); ax[k].legend(frameon=False, fontsize=8)
        ax[k].set_xlabel("excess duration (log10, at equal size and distance)")
    ax[0].set_title("W1 infrasound"); ax[1].set_title("W2 snow"); ax[2].set_title("noise check")
    fig.tight_layout(); fig.savefig(os.path.join(O, "witness.png"), dpi=120)


if __name__ == "__main__":
    main()
