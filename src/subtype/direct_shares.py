"""Direct shares of acoustic and repeating su, 2020-2025, from the observations themselves (no seismic-shape model):
every su in the infrasound scan (since 14 Jul 2020, located, <= 10 km from the summit, M >= 0, ~28k).

  acoustic   per group g: fire rate F = a S + (1 - a) Q, so a = (F - Q) / (S - Q)
               S  mean sensitivity, P(rule fires | acoustic source) (infra_geometry)
               Q  mean false-alarm rate: the same rule with the expected acoustic time shifted by SHIFT_S s (the
                  envelope peak of an array is a single maximum, so a real arrival cannot fire the shifted test)
  repeating  REDPy match (redpy_check window and time-shift chance), excess = raw - chance: a lower bound, REDPy
             misses repeaters
  other      1 - acoustic - repeating
Groups: year, month (Pacific), elevation band, distance band, sector, M bin. 95% CI: day-block bootstrap (the
sensitivity model's own uncertainty is not included).
  ~/miniconda3/envs/surface/bin/python src/subtype/direct_shares.py arrivals|shares
Out: /data/wsd01/ak287/subtype/infra_scan/direct/ (arrivals.parquet, events.parquet, result.json)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_scan as IS                                        # noqa: E402
import infrasound as I                                         # noqa: E402
import redpy_check as RC                                       # noqa: E402

O = os.path.join(IS.D, "direct")
SHIFT_S = [100.0, 140.0, 180.0]                                # s after the expected acoustic time, inside the peak window
NB, SEED, TZ = 300, 0, "America/Los_Angeles"
EB = ([0, 2.0, 2.5, 3.0, 3.5, 5], ["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">3.5"])
DB = ([0, 1, 2, 4, 6, 10], ["0-1", "1-2", "2-4", "4-6", "6-10"])
MB = ([-1, 0.5, 1.0, 1.5, 9], ["0-0.5", "0.5-1.0", "1.0-1.5", ">1.5"])


def _arr(a):
    i, p = a
    z = np.load(p, allow_pickle=True)
    if float(z["seis_fs"]) <= 0:
        return []
    _, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
    if not np.isfinite(s_t):
        return []
    out = []
    for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
        snr, tp = I.snr_and_peak(np.asarray(x, float), fs)
        out.append((i, str(nm).split(".")[1], float(d), float(snr), float(tp), float(s_t)))
    return out


def arrivals():
    os.makedirs(O, exist_ok=True)
    R = pd.read_csv(os.path.join(IS.D, "rule.csv"), usecols=["id"])
    with Pool(16) as pool:
        rows = [r for rs in pool.imap(_arr, [(i, os.path.join(IS.D, f"{i}.npz")) for i in R.id], chunksize=50) for r in rs]
    A = pd.DataFrame(rows, columns=["id", "sta", "d", "snr", "tp", "s_t"])
    A.to_parquet(os.path.join(O, "arrivals.parquet"), index=False)
    print(len(A), "pairs", A.id.nunique(), "events"); print("ARRIVALS_DONE")


def fires(A, shift):
    coh = (A.snr >= I.DET_DB) & ((A.tp - A.s_t - A.d / I.C_AIR - shift).abs() <= I.RULE_S)
    g = coh.groupby(A.id).agg(["sum", "size"])
    return (g["size"] >= 3) & (g["sum"] >= I.RULE_N)


def shares():
    rng = np.random.default_rng(SEED)
    A = pd.read_parquet(os.path.join(O, "arrivals.parquet"))
    E = pd.read_parquet(os.path.join(IS.D, "geometry", "events.parquet"))
    f0 = fires(A, 0.0)
    E["fire"] = E.id.map(f0).fillna(False).astype(float)
    E["q"] = np.mean([E.id.map(fires(A, s)).fillna(False).astype(float) for s in SHIFT_S], 0)
    print(f"fire {E.fire.mean():.4f} (rule.csv {E.fires.mean():.4f}); false alarm (shifted) {E.q.mean():.4f}; sensitivity {E.sens.mean():.3f}", flush=True)

    # REDPy
    R = pd.read_csv(RC.REDPY, sep="\t"); R.columns = ["family", "t"]
    r = np.sort(pd.to_datetime(R.t, utc=True, format="ISO8601").values.astype("datetime64[ms]").astype(np.int64) / 1e3)
    t0 = pd.to_datetime(E.t_onset, utc=True, format="ISO8601")
    ts = t0.values.astype("datetime64[ms]").astype(np.int64) / 1e3
    ok = lambda o: ((o >= RC.LAG_LO) & (o <= RC.LAG_HI)).astype(float)
    E["rep"] = ok(RC.nearest(r, ts)[1]); E["rep_chance"] = np.mean([ok(RC.nearest(r, ts + s)[1]) for s in RC.SHIFTS], 0)
    E = E[t0 < pd.Timestamp(R.t.max(), tz="UTC")].reset_index(drop=True)

    lt = pd.to_datetime(E.t_onset, utc=True, format="ISO8601").dt.tz_convert(TZ)
    E["year"], E["month"], E["day"] = lt.dt.year, lt.dt.month, lt.dt.floor("D")
    E["eb"] = pd.cut(E.surf_elev_km, EB[0], labels=EB[1]).astype(str); E["db"] = pd.cut(E.d_summit_km, DB[0], labels=DB[1]).astype(str)
    E["mb"] = pd.cut(E.M, MB[0], labels=MB[1]).astype(str); E["all"] = "all"
    E.to_parquet(os.path.join(O, "events.parquet"), index=False)

    groups = ["all", "year", "month", "eb", "db", "sector", "mb"]
    codes = {g: pd.factorize(E[g])[0] for g in groups}; names = {g: pd.factorize(E[g])[1] for g in groups}
    dcode, dn = pd.factorize(E.day)
    V = {k: E[k].to_numpy(float) for k in ["fire", "q", "sens", "rep", "rep_chance"]}

    def est(w):
        out = {}
        for g in groups:
            n = len(names[g]); den = np.bincount(codes[g], w, n)
            m = {k: np.bincount(codes[g], w * v, n) / np.where(den > 0, den, np.nan) for k, v in V.items()}
            a = (m["fire"] - m["q"]) / (m["sens"] - m["q"]); rp = m["rep"] - m["rep_chance"]
            out[g] = np.c_[a, rp, 1 - a - rp, m["fire"], m["q"], m["sens"]]
        return out

    obs = est(np.ones(len(E)))
    B = [est(np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode].astype(float)) for _ in range(NB)]
    res = dict(n=len(E), shift_s=SHIFT_S, note="acoustic = (F - Q) / (S - Q); repeating = REDPy excess (lower bound)")
    for g in groups:
        lo, hi = np.nanpercentile([b[g] for b in B], [2.5, 97.5], axis=0)
        order = sorted(range(len(names[g])), key=lambda k: str(names[g][k]).zfill(4))
        res[g] = {str(names[g][k]): dict(n=int((codes[g] == k).sum()),
                                         acoustic=[round(float(obs[g][k, 0]), 3), round(float(lo[k, 0]), 3), round(float(hi[k, 0]), 3)],
                                         repeating=[round(float(obs[g][k, 1]), 3), round(float(lo[k, 1]), 3), round(float(hi[k, 1]), 3)],
                                         other=[round(float(obs[g][k, 2]), 3), round(float(lo[k, 2]), 3), round(float(hi[k, 2]), 3)],
                                         F=round(float(obs[g][k, 3]), 4), Q=round(float(obs[g][k, 4]), 4), S=round(float(obs[g][k, 5]), 3))
                  for k in order}
        print(g, flush=True)
        for k, v in res[g].items():
            print(f"  {k:>8} n {v['n']:5d}  acoustic {v['acoustic']}  repeating {v['repeating']}  F {v['F']} Q {v['Q']} S {v['S']}", flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("SHARES_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["arrivals", "shares"]); a = ap.parse_args()
    {"arrivals": arrivals, "shares": shares}[a.step]()
