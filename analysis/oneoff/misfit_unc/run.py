"""AmpLoc uncertainty from the grid misfit (P ∝ exp(-RSS/2σ²)) vs the station bootstrap, on the PNSN su references."""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
import amploc_fast as A
L, U = "/data/wsd01/ak287/locate/days", "/data/wsd01/ak287/locate/uncert"
S = A.AmpLocSetup(); B = np.pi * 6 / (S.Q * S.beta)
FLAT = np.linspace(S.latvec[0], S.latvec[-1], 121); FLON = np.linspace(S.lonvec[0], S.lonvec[-1], 121)
CELL = 0.25 ** 2


def rss_surface(epi, el, lnA):
    """Constrained LS (slope clipped to [-10, 0]) residual sum of squares at every node: (..., ndep)."""
    r = np.sqrt(epi[..., None, :] ** 2 + (S.depvec[:, None] + el[None, :]) ** 2)
    x, y = np.log(r), lnA + B * r
    dx, dy = x - x.mean(-1, keepdims=True), y - y.mean(-1, keepdims=True)
    s = np.clip((dx * dy).sum(-1) / (dx * dx).sum(-1), -10, 0)
    return ((dy - s[..., None] * dx) ** 2).sum(-1)


def stations(day, i, w):
    am = pd.read_csv(f"{L}/{day}/amps.csv"); am = am[(am.id == i) & (am.win == w) & (am.freq == 6) & (am.snr >= 2)]
    am = am.drop_duplicates("nslc"); am = am[am.nslc.isin(S.sta_index)]
    idx = np.array([S.sta_index[n] for n in am.nslc]); return idx, np.log(am.amp.values)


def pool_day(day):
    """Best-fit RSS and n for every gated event of one day (no reference locations used)."""
    f = f"{L}/{day}/locations.csv"
    if not os.path.exists(f): return []
    lo = pd.read_csv(f)
    if "amp_max_snr2_win" not in lo: return []
    lo = lo[["id", "amp_max_snr2_win"]].dropna()
    if lo.empty: return []
    am = pd.read_csv(f"{L}/{day}/amps.csv"); am = am[(am.freq == 6) & (am.snr >= 2) & am.nslc.isin(S.sta_index)]
    out = []
    for r in lo.itertuples():
        g = am[(am.id == r.id) & (am.win == int(r.amp_max_snr2_win))].drop_duplicates("nslc")
        if len(g) < 5: continue
        idx = np.array([S.sta_index[n] for n in g.nslc])
        out.append((rss_surface(S.coarse_epi[..., idx], S.sta_el[idx], np.log(g.amp.values)).min(), len(g)))
    return out


def one_ref(a):
    i, day, w, plat, plon = a
    idx, lnA = stations(day, i, w)
    epi = A.epi_km(FLAT, FLON, S.sta_lat[idx], S.sta_lon[idx])
    R = rss_surface(epi, S.sta_el[idx], lnA)
    ia, io = np.abs(FLAT - plat).argmin(), np.abs(FLON - plon).argmin()
    inside = S.latvec[0] <= plat <= S.latvec[-1] and S.lonvec[0] <= plon <= S.lonvec[-1]
    return i, len(idx), R, (ia, io) if inside else None


def region(R, sig):
    """90% highest-probability region (depth marginalised): (P map, cutoff)."""
    P = np.exp(-(R - R.min()) / (2 * sig ** 2)).sum(-1); P /= P.sum()
    v = np.sort(P.ravel())[::-1]; cut = v[np.searchsorted(np.cumsum(v), 0.9)]
    return P, cut


if __name__ == "__main__":
    E = pd.read_csv(f"{U}/ref_errors.csv"); E = E[(E.cls == "su") & (E.method == "amp_max_snr2")]
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "day"])
    P = pd.read_csv(f"{U}/ref_pnsn.csv")[["evid", "lat", "lon"]].drop_duplicates("evid")
    E = E.merge(C, on="id").merge(P, on="evid").drop_duplicates("id")
    E["win"] = [int(pd.read_csv(f"{L}/{d}/locations.csv").set_index("id").amp_max_snr2_win[i]) for i, d in zip(E.id, E.day)]
    print("refs", len(E))
    # 1) sigma from catalog residuals (truth-free): random 400 days
    days = sorted(os.listdir(L)); rng = np.random.default_rng(0)
    with Pool(24) as p:
        pr = [x for d in p.imap_unordered(pool_day, rng.choice(days, 400, replace=False)) for x in d]
        refs = p.map(one_ref, [(r.id, r.day, r.win, r.lat, r.lon) for r in E.itertuples()])
    rss, n = np.array(pr).T
    for dof in (4, 5):
        print(f"pooled sigma (dof n-{dof}) from {len(rss)} catalog events: {np.sqrt(rss.sum() / (n - dof).clip(0.5).sum()):.3f}")
    sig0 = np.sqrt(rss.sum() / (n - 4).sum())
    E = E.set_index("id")
    fac = np.exp(np.linspace(np.log(0.25), np.log(8), 60))
    cov, rad = np.zeros((len(refs), len(fac)), bool), np.zeros((len(refs), len(fac)))
    for k, (i, nn, R, cell) in enumerate(refs):
        for j, f in enumerate(fac):
            Pm, cut = region(R, sig0 * f)
            cov[k, j] = cell is not None and Pm[cell] >= cut
            rad[k, j] = np.sqrt((Pm >= cut).sum() * CELL / np.pi)
    ids = [r[0] for r in refs]; err = E.loc[ids, "err_km"].values; u90 = E.loc[ids, "u90_km"].values
    j1 = np.argmin(np.abs(fac - 1))
    print(f"\nsigma0 = {sig0:.3f} (ln units), uncalibrated: coverage {cov[:, j1].mean():.2f}, median eq. radius {np.median(rad[:, j1]):.1f} km")
    print("coverage by factor:", {round(f, 2): round(c, 2) for f, c in zip(fac[::6], cov[:, ::6].mean(0))})
    # 2) calibrated, honest: 2-fold CV repeated 200x for both methods
    out = {"misfit": [], "boot": []}
    for rep in range(200):
        m = rng.permutation(len(ids)) < len(ids) // 2
        for tr, te in ((m, ~m), (~m, m)):
            j = np.argmax(cov[tr].mean(0) >= 0.9)                            # smallest factor covering 90% of train
            out["misfit"].append((cov[te, j].mean(), np.median(rad[te, j])))
            k = np.quantile(err[tr] / u90[tr], 0.9)
            out["boot"].append(((err[te] <= k * u90[te]).mean(), np.median(k * u90[te])))
    from scipy.stats import spearmanr
    jall = np.argmax(cov.mean(0) >= 0.9)
    print(f"\nall-data calibrated factor {fac[jall]:.2f} -> sigma {sig0 * fac[jall]:.3f}")
    for k_, v in out.items():
        v = np.array(v); print(f"{k_:7s} held-out coverage median {np.median(v[:, 0]):.2f} [5-95% {np.quantile(v[:, 0], .05):.2f}-{np.quantile(v[:, 0], .95):.2f}]"
                               f"  median radius {np.median(v[:, 1]):.1f} km")
    print("raw bootstrap: coverage", (err <= u90).mean().round(2), "median u90", np.median(u90).round(1))
    print("spearman(size, err): misfit", round(spearmanr(rad[:, jall], err)[0], 2), " boot", round(spearmanr(u90, err)[0], 2))
    nn = np.array([r[1] for r in refs])
    for lab, sel in (("5-6 sta", nn <= 6), ("7+ sta", nn >= 7)):
        print(f"{lab}: n {sel.sum()}  misfit cov {cov[sel, jall].mean():.2f} rad {np.median(rad[sel, jall]):.1f} | "
              f"boot(k=0.84) cov {(err[sel] <= 0.84 * u90[sel]).mean():.2f} rad {np.median(0.84 * u90[sel]):.1f}")
    pd.DataFrame(dict(id=ids, n=nn, err=err, u90=u90, rad_cal=rad[:, jall], cov_cal=cov[:, jall], rad_raw=rad[:, j1], cov_raw=cov[:, j1])).to_csv("per_event.csv", index=False)
