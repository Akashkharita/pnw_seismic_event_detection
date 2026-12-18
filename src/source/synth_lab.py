"""PhD physics lab, E3 (5 Dec 2026): synthetic sources through the empirical path -> do the features behave like the data?

Three source hypotheses (band envelopes of radiated amplitude, bands 1-2, 2-4, 4-8, 8-16 Hz, every DT s):
  point   short pulse (icequake-like): Gaussian, sigma 0.5-1.5 s, corner ~ 6-12 Hz
  fall    impact train: Poisson impacts at rate lam0 exp(-t / tau), tau 3-12 s, up to T 10-40 s; each impact a 0.4-s
          pulse, lognormal size, flat (velocity) spectrum to 16 Hz (Farin et al. impacts of dm blocks have corners
          well above 16 Hz); plus a sliding/rolling hum (smooth, f^-1) that follows the mass still in motion
  flow    smooth entraining flow: amplitude rises over Tr (10-30 s), holds, decays; total 30-120 s; spectrum f^-1 (velocity)
          with a weak flat turbulence component; the source slides down the DEM path at v 10-40 m/s
Path (from the data): amplitude r^-0.5 10^(-K_b r) (path_site K per band), travel time r / 2 km/s, scattering coda
exp(-t / TC_b) per band with TC_b chosen so that a 1-s point source gives the observed icequake 2-4 Hz duration;
station geometry and noise of real events (env_store: noise per station and band, scaled by a random event size).
Features: physics_lab.measure_one logic on the synthetic envelopes (2-s RMS smoothing applied). Outputs: feature medians
per source type next to the reference medians; feature vs distance slopes; fall vs flow and point vs mass-movement AUC
per distance bin and SNR bin.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/synth_lab.py
Out: W/physics_lab/synth.parquet, synth.json
"""
import os, sys, json, math
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import physics_lab as PL                                       # noqa: E402
W = P.W; O = os.path.join(W, "physics_lab"); ES = os.path.join(W, "env_store")
DT = 0.5; FC = np.array([1.5, 3.0, 6.0, 12.0])
K = np.array([json.load(open(os.path.join(W, "model2.json")))["model"][b]["K"] for b in ["1-2", "2-4", "4-8", "8-16"]])
TC = np.array([3.0, 2.5, 2.0, 1.5])
N_PER, SEED = 400, 0


def source(kind, rng):
    t = np.arange(0, 180, DT); A = np.zeros((4, len(t))); path_km = 0.0
    if kind == "point":
        s = rng.uniform(0.5, 1.5); fc = rng.uniform(6, 12); a = np.exp(-0.5 * ((t - 5) / s) ** 2)
        A = a[None, :] * (1 / (1 + (FC / fc) ** 2))[:, None]
    elif kind == "fall":
        T = rng.uniform(10, 40); tau = rng.uniform(3, 12); lam0 = rng.uniform(1, 4)
        imp = np.zeros(len(t)); tt = 5.0
        while tt < 5 + T:
            tt += rng.exponential(1 / (lam0 * np.exp(-(tt - 5) / tau) + 1e-3))
            if tt < 5 + T:
                i = int(tt / DT); imp[i:i + 1] += rng.lognormal(0, 0.8)
        imp = np.convolve(imp, np.ones(1), "same")
        moving = np.clip(1 - (t - 5) / T, 0, 1) * (t >= 5)
        hum = 0.25 * moving * np.exp(-(t - 5).clip(0) / (2 * tau))
        A = imp[None, :] * np.ones((4, 1)) + hum[None, :] * (1 / FC)[:, None] * 1.5
        path_km = rng.uniform(0.1, 0.6)
    else:
        T = rng.uniform(30, 120); Tr = rng.uniform(10, 30) * min(1, T / 60)
        env = np.interp(t - 5, [0, Tr, 0.6 * T, T], [0, 1, 0.8, 0], left=0, right=0)
        env = env * (1 + 0.3 * rng.standard_normal(len(t))).clip(0.2)
        A = env[None, :] * ((1 / FC) * 1.5 + 0.08)[:, None]
        path_km = rng.uniform(0.5, 3.0) * min(1, T / 60)
    return t, A, path_km


def propagate(t, A, path_km, geo, rng):
    """geo: dict with station lat/lon/elev arrays, source lat/lon/elev, DEM path (moving_source.descent) -> envelopes."""
    n_t = len(t); src_s = np.clip((t - 5) / max(t[-1], 1) * 0 + 0, 0, None)
    act = A.sum(0) > 0; t_act = t[act]
    s_along = np.zeros(n_t)
    if path_km > 0 and act.any():
        v = path_km / max(t_act[-1] - t_act[0], 1.0); s_along = np.clip((t - t_act[0]) * v, 0, path_km)
    p = geo["path"]; plat = np.interp(s_along, p.s_km, p.lat); plon = np.interp(s_along, p.s_km, p.lon); pel = np.interp(s_along, p.s_km, p.elev)
    k = 111.32 * math.cos(math.radians(46.85)); out = []
    for j in range(len(geo["lat"])):
        r = np.sqrt(((plat - geo["lat"][j]) * 110.57) ** 2 + ((plon - geo["lon"][j]) * k) ** 2 + ((pel - geo["elev"][j]) / 1000) ** 2).clip(0.3)
        E = np.zeros((4, n_t))
        for b in range(4):
            amp2 = (A[b] * r ** -0.5 * 10 ** (-K[b] * r)) ** 2
            idx = np.clip(np.round((t + r / 2.0) / DT).astype(int), 0, n_t - 1); e = np.zeros(n_t); np.add.at(e, idx, amp2)
            kern = np.exp(-np.arange(0, 8 * TC[b], DT) / TC[b]); e = np.convolve(e, kern)[:n_t]
            e = np.convolve(e, np.ones(4) / 4, "same")
            E[b] = e
        out.append(E)
    return out


def measure(Es, noise, t_rel):
    rows = []
    for E, N in zip(Es, noise):
        env = np.sqrt(E + N[:, None] ** 2)
        full = np.concatenate([np.repeat(N[:, None], 240, 1), env], 1)
        tt = np.r_[np.arange(-120, 0, DT), t_rel]
        z = dict(t=tt, env=full[None], noise=N[None], sta=np.array(["S"]), cha=np.array(["X"]), d_km=np.array([0.0]), fs=np.array([100.0]))
        np.savez(os.path.join("/dev/shm", f"syn_{os.getpid()}.npz"), **z)
        PL.ES = "/dev/shm"; r = PL.measure_one(f"syn_{os.getpid()}")
        rows.append(r[0] if r else None)
    return rows


def one(args):
    kind, seed, geo_list = args
    import moving_source as MS
    rng = np.random.default_rng(seed); geo = geo_list[rng.integers(len(geo_list))]
    t, A, path_km = source(kind, rng)
    Es = propagate(t, A, path_km, geo, rng)
    size = 10 ** rng.uniform(-0.5, 1.5)
    noise = [geo["noise"][j] / size for j in range(len(Es))]
    rows = measure(Es, noise, t)
    out = []
    for j, r in enumerate(rows):
        if r is None:
            continue
        r.update(kind=kind, sim=f"{kind}{seed}", d_km=float(geo["d"][j]), geo=geo["id"]); out.append(r)
    return out


def geos():
    import moving_source as MS
    H = MS.dem(); E = pd.read_csv(os.path.join(ES, "events.csv")); E = E[E.kind.isin(["mm"]) & ~E.group.isin(["noise"])]
    G = []
    for r in E.itertuples():
        p = os.path.join(ES, f"{r.id}.npz")
        if not os.path.exists(p) or not np.isfinite(r.elev):
            continue
        z = np.load(p)
        ok = np.isfinite(z["noise"]).all(1) & (z["noise"] > 0).all(1)
        if ok.sum() < 5:
            continue
        G.append(dict(id=r.id, lat=z["lat"][ok], lon=z["lon"][ok], elev=np.nan_to_num(z["elev"][ok], nan=2000.0), d=z["d_km"][ok],
                      noise=z["noise"][ok].astype(float) / np.nanmedian(z["noise"][ok][:, 1]) * 1e-3,
                      path=MS.descent(H, r.lat, r.lon, max_km=4)))
    return G


def main():
    from sklearn.metrics import roc_auc_score
    G = geos(); print(len(G), "geometries", flush=True)
    jobs = [(k, SEED + 1000 * i + j, G) for i, k in enumerate(["point", "fall", "flow"]) for j in range(N_PER)]
    with Pool(24) as p:
        S = pd.DataFrame([x for y in p.map(one, jobs, chunksize=8) for x in y])
    S.to_parquet(os.path.join(O, "synth.parquet"), index=False)
    S = S[S.snr_db >= 15]
    ev = S.groupby(["sim", "kind"])[["dur_q_24", "dur_e_bb", "rise_bb", "hf_48_24", "hf_816_24", "lf_12_24", "evo_816_24"]].median().reset_index()
    res = dict(n_sim=ev.kind.value_counts().to_dict(), medians=ev.groupby("kind").median(numeric_only=True).round(2).to_dict(orient="index"))
    R = pd.read_parquet(os.path.join(O, "events.parquet"))
    res["ref_medians_raw"] = R[R.group.isin(["rockfall", "ice fall", "snow avalanche", "icequake", "summit LF"])].groupby("group")[
        ["dur_q_24", "dur_e_bb", "rise_bb", "hf_48_24", "hf_816_24", "lf_12_24", "evo_816_24"]].median().round(2).to_dict(orient="index")
    import statsmodels.formula.api as smf
    res["slope_vs_distance"] = {}
    for k, d in S.groupby("kind"):
        res["slope_vs_distance"][k] = {f: round(float(smf.ols(f"{f} ~ C(sim) + d_km", d.dropna(subset=[f])).fit().params["d_km"]), 3)
                                       for f in ["dur_q_24", "rise_bb", "evo_816_24", "hf_816_24"]}
    res["auc_fall_flow_by_distance"] = {}
    F2 = S[S.kind.isin(["fall", "flow"])].assign(bin=lambda d: pd.cut(d.d_km, [0, 3, 6, 10, 20]))
    for b, d in F2.groupby("bin"):
        y = (d.kind == "flow").astype(int)
        res["auc_fall_flow_by_distance"][str(b)] = {f: round(float(max(roc_auc_score(y, d[f].fillna(d[f].median())), 1 - roc_auc_score(y, d[f].fillna(d[f].median())))), 3)
                                                     for f in ["dur_q_24", "dur_e_bb", "rise_bb", "evo_816_24", "hf_816_24"]}
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    json.dump(res, open(os.path.join(O, "synth.json"), "w"), indent=1)
    print("SYN_DONE", flush=True)


if __name__ == "__main__":
    main()
