"""Per-event storm-avalanche probability for su, and a blind check against NWAC avalanche observations (11 Dec 2026).

Built on C144: after fresh snow (winter, ERA5 snow72 >= q, eq_control rule) su run longer than their size, distance and
SNR predict, and earthquakes measured the same way do not (eq control passed). Model: the su population at fresh-snow
times = the no-new-snow population (winter, snow72 == 0) + an extra avalanche population with share pi:
    f_fresh(x) = (1 - pi) f_none(x) + pi f_aval(x)    ->    P(aval | x, fresh) = 1 - (1 - pi) f_none(x) / f_fresh(x)
x = excess duration, surface elevation, M. The density ratio comes from an out-of-fold classifier fresh vs none
(day-grouped folds, logistic on splines). pi is anchored on short events (ex < 0), assumed to hold no avalanches:
1 - pi = P_fresh(ex < 0) / P_none(ex < 0). Same for light-snow times (0 < snow72 < q). No-new-snow winter su get 0 by
construction (baseline) and summer su are not scored, so P is "extra avalanche probability over the no-new-snow baseline".

Blind check (NWAC public observations within 15 km, natural trigger, not used anywhere above): winter days in the
sample are flagged if a natural avalanche was observed that day or up to 2 days later (obs dates lag the event).
 1. Seismic only: long-tail share (ex > 0.2) on NWAC days vs other days of the same snow stratum (stratified ratio).
 2. Does mean daily P(aval) predict NWAC days better than snow72 alone? (day-level AUC, same seasons)

  ~/miniconda3/envs/surface/bin/python src/subtype/aval_score.py
Out: /data/wsd01/ak287/subtype/aval_score/{events.parquet, days.parquet, summary.txt, aval_score.png}
"""
import os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eq_control as EC                                        # noqa: E402

O = "/data/wsd01/ak287/subtype/aval_score"
PC = "/data/wsd01/ak287/source/epoch/physics_catalog/events.parquet"
NWAC = "/data/wsd01/ak287/source/epoch/audit/nwac/rainier.csv"
TAIL, NB, K = 0.2, 1000, 5
RNG = np.random.default_rng(11)
FORM = "y ~ bs(exc, df=4, lower_bound=-1.5, upper_bound=1.5) + bs(elc, df=3, lower_bound=0.3, upper_bound=4.5) + M"


def events():
    P = pd.read_parquet(PC).dropna(subset=["dur_e_bb_r", "M", "d_summit_km", "snr_db", "surf_elev_km"])
    P["ld"] = np.log10(P.dur_e_bb_r)
    P["ex"] = smf.ols("ld ~ bs(M, df=5) + bs(d_summit_km, df=4) + snr_db + C(n_sta)", P).fit().resid
    s72, q = EC.snow72(); P = EC.tag(P, "t", s72, q)
    loc = pd.to_datetime(P.t, utc=True).dt.tz_convert("America/Los_Angeles")
    win = loc.dt.month.isin([11, 12, 1, 2, 3, 4])
    P["g"] = np.where(win & (P.snow72 > 0) & (P.snow72 < q), "light", P.g)
    P["g"] = np.where(~win, "summer", P.g)                    # May-Oct: not scored
    P["lday"] = loc.dt.floor("D").dt.tz_localize(None)
    return P, q


def score(P, grp, out):
    """Out-of-fold P(aval | x) for stratum grp against the no-new-snow baseline."""
    D = P[P.g.isin([grp, "none"])].copy(); D["y"] = (D.g == grp).astype(int)
    D["exc"] = D.ex.clip(-1.49, 1.49); D["elc"] = D.surf_elev_km.clip(0.31, 4.49)
    days = D.lday.unique(); RNG.shuffle(days); fold = dict(zip(days, np.arange(len(days)) % K))
    D["fold"] = D.lday.map(fold); D["p"] = np.nan
    for k in range(K):
        tr, te = D.fold != k, D.fold == k
        f = smf.logit(FORM, D[tr]).fit(disp=0)
        D.loc[te, "p"] = f.predict(D[te]).clip(1e-4, 1 - 1e-4)
    nf, nn = (D.y == 1).sum(), (D.y == 0).sum()
    r = (1 - D.p) / D.p * nf / nn                              # f_none / f_fresh
    a = D[D.ex < 0]; one_m_pi = ((a.y == 1).sum() / nf) / ((a.y == 0).sum() / nn)
    pi = 1 - one_m_pi
    D["p_aval"] = (1 - one_m_pi * r).clip(0, 1)
    S = D[D.y == 1]
    out.append(f" {grp} (n {nf}) vs none (n {nn}): pi (extra share, ex<0 anchor) {pi:.2f}; P(aval) mean {S.p_aval.mean():.2f}, "
               f"median {S.p_aval.median():.2f}, >0.5: {(S.p_aval > 0.5).mean():.1%} ({(S.p_aval > 0.5).sum()} events), "
               f">0.8: {(S.p_aval > 0.8).sum()}; sum P = {S.p_aval.sum():.0f} expected avalanches")
    return S.p_aval, pi


def nwac_days():
    N = pd.read_csv(NWAC); N = N[N.trigger.astype(str).str.strip().eq("N")]
    d = pd.to_datetime(N.date).dt.floor("D")
    flag = set()
    for x, known in zip(d, N.date_known.astype(str).eq("True")):
        flag.update([x] if known else [x - pd.Timedelta(days=k) for k in range(3)])
    return flag, N


def blind(P, out):
    flag, N = nwac_days()
    lo, hi = pd.to_datetime(N.date).min(), pd.Timestamp("2025-12-31")
    W = P[P.g.isin(["none", "light", "fresh"]) & (P.lday >= pd.Timestamp("2023-11-01")) & (P.lday <= hi)].copy()
    W["nwac"] = W.lday.isin(flag)
    out.append(f"\nBlind NWAC check: {len(N)} natural obs within 15 km, {len(flag)} flagged days; sample su in winters 2023/24-2025 "
               f"n {len(W)} on {W.lday.nunique()} days, {W.nwac.sum()} su on {W[W.nwac].lday.nunique()} NWAC days")
    W["longt"] = W.ex > TAIL
    out.append(" 1. seismic only (long-tail share), NWAC day vs other day, by snow stratum:")
    rows = []
    for g in ["none", "light", "fresh"]:
        Z = W[W.g == g]; a, b = Z[Z.nwac], Z[~Z.nwac]
        out.append(f"    {g:5s}: NWAC n {len(a):4d} tail {a.longt.mean():.1%} | other n {len(b):4d} tail {b.longt.mean():.1%}")
        rows.append((g, a.longt.sum(), len(a), b.longt.sum(), len(b)))
    # Mantel-Haenszel risk ratio + day bootstrap within strata
    def mh(Z):
        num = den = 0.0
        for g, z in Z.groupby("g"):
            a, b = z[z.nwac], z[~z.nwac]; n = len(z)
            if len(a) and len(b):
                num += a.longt.sum() * len(b) / n; den += b.longt.sum() * len(a) / n
        return num / max(den, 1e-9)
    est = mh(W); G = [g for _, g in W.groupby("lday")]; B = []
    for _ in range(NB):
        B.append(mh(pd.concat([G[i] for i in RNG.integers(0, len(G), len(G))])))
    out.append(f"    stratified long-tail ratio NWAC/other {est:.2f} [{np.percentile(B, 2.5):.2f},{np.percentile(B, 97.5):.2f}]")
    # 2. day level
    from sklearn.metrics import roc_auc_score
    Dy = W.groupby("lday").agg(nwac=("nwac", "first"), p=("p_aval", "mean"), s72=("snow72", "max"), longt=("longt", "mean"), n=("id", "size")).reset_index()
    for c in ["s72", "p", "longt"]:
        out.append(f" 2. day-level AUC for NWAC days ({Dy.nwac.sum()} of {len(Dy)}): {c:4s} {roc_auc_score(Dy.nwac, Dy[c]):.2f}")
    f = smf.logit("nwac ~ np.log1p(s72) + longt", Dy.assign(nwac=Dy.nwac.astype(int))).fit(disp=0)
    out.append(f"    logit NWAC day ~ log snow72 + tail share: tail coef {f.params['longt']:+.2f} (p {f.pvalues['longt']:.2f}), "
               f"snow coef {f.params['np.log1p(s72)']:+.2f} (p {f.pvalues['np.log1p(s72)']:.3f})")
    return W, Dy


def main():
    os.makedirs(O, exist_ok=True); out = []
    P, q = events(); out.append(f"{len(P)} su; strata {P.g.value_counts().to_dict()}; fresh = winter snow72 >= {q:.2f} cm")
    P["p_aval"] = np.where(P.g == "none", 0.0, np.nan); PI = {}
    for g in ["fresh", "light"]:
        s, PI[g] = score(P, g, out); P.loc[s.index, "p_aval"] = s
    # where the likely avalanches are
    F = P[P.g == "fresh"]
    for lo, hi in [(0, 2.5), (2.5, 3.2), (3.2, 5)]:
        z = F[(F.surf_elev_km >= lo) & (F.surf_elev_km < hi)]
        out.append(f"   fresh, elevation {lo}-{hi} km: n {len(z)}, mean P {z.p_aval.mean():.2f}, sum P {z.p_aval.sum():.0f}")
    for lo, hi in [(-1, 0), (0, 0.5), (0.5, 3)]:
        z = F[(F.M >= lo) & (F.M < hi)]
        out.append(f"   fresh, M {lo}-{hi}: n {len(z)}, mean P {z.p_aval.mean():.2f}")
    W, Dy = blind(P, out)
    P[["id", "t", "M", "surf_elev_km", "d_summit_km", "dur_e_bb_r", "ex", "snow72", "g", "p_aval", "fire"]].to_parquet(os.path.join(O, "events.parquet"))
    Dy.to_parquet(os.path.join(O, "days.parquet"))
    open(os.path.join(O, "summary.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out)); plot(P, Dy); print("AVAL_SCORE_DONE")


def plot(P, Dy):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for g, c in [("fresh", "#1d4ed8"), ("light", "#60a5fa"), ("none", "#9ca3af")]:
        ax[0].hist(P[P.g == g].ex, np.linspace(-0.6, 0.9, 61), density=True, histtype="step", lw=2, color=c, label=f"{g} ({(P.g == g).sum()})")
    ax[0].axvline(TAIL, c="k", ls=":", lw=.8); ax[0].set_yscale("log"); ax[0].legend(frameon=False); ax[0].set_xlabel("excess duration (log10)")
    F = P[P.g == "fresh"]; ax[1].scatter(F.ex, F.p_aval, s=3, c=F.surf_elev_km, cmap="viridis"); ax[1].set_xlabel("excess duration"); ax[1].set_ylabel("P(avalanche), fresh snow")
    for k, c in [(True, "#b91c1c"), (False, "#6b7280")]:
        ax[2].hist(Dy[Dy.nwac == k].longt, np.linspace(0, 1, 21), density=True, histtype="step", lw=2, color=c, label="NWAC day" if k else "other day")
    ax[2].legend(frameon=False); ax[2].set_xlabel("daily long-tail share")
    fig.tight_layout(); fig.savefig(os.path.join(O, "aval_score.png"), dpi=120)


if __name__ == "__main__":
    main()
