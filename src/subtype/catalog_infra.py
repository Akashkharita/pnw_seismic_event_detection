"""How many catalog su since mid 2020 are rock/ice falls? The infrasound arrival rule (C79) on a magnitude-stratified sample.

447,849 su since 14 Jul 2020 are too many to fetch one by one, so: located su within CAND_KM of the summit, N_PER random
events per magnitude bin (all of them when the bin is smaller). Per event: infrasound as infrasound.fetch_one (one
element per array within 30 km of the event location) and the catalog's top station (Z) for the seismic peak, window
t0 - 120 s to t0 + POST_S. Rule exactly as infrasound.rule.

Share of rock/ice falls s from the firing rate f: f = s h + (1 - s) q with h = rule hit rate on rock/ice-fall
references (11/18) and q = false-alarm rate on icequake + summit LF references (12/280), so s = (f - q) / (h - q);
bootstrap over events, h and q for the interval.

  ~/miniconda3/envs/surface/bin/python src/subtype/catalog_infra.py sample|fetch|rule
Out: W/cat_infra/sample.csv, W/cat_infra/<id>.npz, data/subtype/catalog_infra.csv, catalog_infra.txt
"""
import os, sys, io, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F
import infrasound as I

D = os.path.join(F.W, "cat_infra")
CAND_KM, N_PER, POST_S = 10.0, 600, 320.0
M_BINS = [-0.5, 0.0, 0.5, 1.0, 9.0]
H, NH, Q, NQ = 11, 18, 12, 280                       # C79 rule hits / totals
OUT = os.path.join(F.REPO, "data", "subtype")


def sample():
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "M", "d_summit_km", "lat", "lon", "top_station"])
    C = C[(C.label == "su") & (C.t_onset >= I.T_START) & (C.d_summit_km <= CAND_KM) & C.lat.notna() & C.M.notna()]
    C["m_bin"] = pd.cut(C.M, M_BINS, right=False)
    C = C[C.m_bin.notna()]
    pop = C.groupby("m_bin", observed=True).size().rename("population")
    S = C.groupby("m_bin", observed=True, group_keys=False).apply(lambda g: g.sample(min(len(g), N_PER), random_state=0))
    S.to_csv(os.path.join(D, "sample.csv"), index=False)
    pop.to_csv(os.path.join(D, "population.csv"))
    print(pd.concat([pop, S.groupby("m_bin", observed=True).size().rename("sample")], axis=1).to_string())


def fetch_one(r, S):
    import obspy
    from other_volcanoes import raw_station
    from obspy import UTCDateTime
    p = os.path.join(D, f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    t = pd.Timestamp(r["t_onset"])
    a, b = t - pd.Timedelta(seconds=F.LONG_PRE), t + pd.Timedelta(seconds=POST_S)
    data, names, fs, dist = [], [], [], []
    for s in I.pick(S, t, r["lat"], r["lon"]).itertuples():
        buf = I.get(s.net, s.sta, s.loc, s.cha, a, b)
        if not buf:
            continue
        tr = obspy.read(io.BytesIO(buf)).merge(fill_value=0)[0]
        if tr.stats.npts < 0.8 * (b - a).total_seconds() * tr.stats.sampling_rate:
            continue
        off = int(round((pd.Timestamp(tr.stats.starttime.datetime, tz="UTC") - a).total_seconds() * tr.stats.sampling_rate))
        x = tr.data.astype(np.float32)
        data.append(np.concatenate([np.zeros(max(off, 0), np.float32), x[max(-off, 0):]]))
        names.append(f"{s.net}.{s.sta}"); fs.append(tr.stats.sampling_rate); dist.append(s.d)
    seis, seis_fs = np.zeros(1, np.float32), 0.0
    if isinstance(r["top_station"], str) and r["top_station"]:
        ua, ub = UTCDateTime(a.to_pydatetime()), UTCDateTime(b.to_pydatetime())
        st = raw_station(".".join(r["top_station"].split(".")[:2]), ua, ub).select(component="Z")
        if len(st):
            st.merge(fill_value=0)
            tr = max(st, key=lambda x: x.stats.npts)
            off = int(round((tr.stats.starttime - ua) * tr.stats.sampling_rate))
            x = tr.data.astype(np.float32)
            seis, seis_fs = np.concatenate([np.zeros(max(off, 0), np.float32), x[max(-off, 0):]]), tr.stats.sampling_rate
    np.savez_compressed(p + ".tmp.npz", data=np.array(data, dtype=object), stations=np.array(names), fs=np.array(fs),
                        dist=np.array(dist), seis=seis, seis_fs=seis_fs, allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return len(names)


def fetch():
    import threading, relabel_stream
    relabel_stream.IRIS_LOCK = threading.Semaphore(4)
    S = pd.read_csv(os.path.join(I.D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    S["lat"] = S.lat.astype(float); S["lon"] = S.lon.astype(float)
    E = pd.read_csv(os.path.join(D, "sample.csv")).to_dict("records")
    print(len(E), "events", flush=True)

    def one(r):
        try:
            return fetch_one(r, S)
        except Exception as ex:
            return "error " + repr(ex)[:100]
    err = 0
    with ThreadPoolExecutor(6) as ex:
        for i, n in enumerate(ex.map(one, E)):
            err += str(n).startswith("error")
            if i % 100 == 0 or str(n).startswith("error"):
                print(f"{i + 1}/{len(E)} errors {err}: {n}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def judge(p):
    """Rule on one fetched event file: None when untestable (< 3 arrays or no seismic peak)."""
    z = np.load(p, allow_pickle=True)
    if float(z["seis_fs"]) <= 0 or len(z["stations"]) < 3:
        return None
    s_db, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
    if not np.isfinite(s_t):
        return None
    n_coh = 0
    for x, fs, d in zip(z["data"], z["fs"], z["dist"]):
        snr, tp = I.snr_and_peak(np.asarray(x, float), fs)
        n_coh += bool(np.isfinite(snr) and snr >= I.DET_DB and abs(tp - s_t - d / I.C_AIR) <= I.RULE_S)
    return dict(s_db=round(s_db, 1), n_infra=len(z["stations"]), n_coh=n_coh, fires=n_coh >= I.RULE_N)


def rule():
    E = pd.read_csv(os.path.join(D, "sample.csv"))
    rows = []
    for r in E.itertuples():
        p = os.path.join(D, f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        e = judge(p)
        if e is None:
            continue
        rows.append(dict(id=r.id, t_onset=r.t_onset, M=r.M, m_bin=r.m_bin, d_summit_km=r.d_summit_km, **e))
    X = pd.DataFrame(rows)
    X.to_csv(os.path.join(OUT, "catalog_infra.csv"), index=False)
    rng = np.random.default_rng(0)

    def share(g, B=2000):
        f = g.fires.mean()
        s = (f - Q / NQ) / (H / NH - Q / NQ)
        bs = []
        for _ in range(B):
            fb = rng.choice(g.fires.to_numpy(), len(g)).mean()
            hb, qb = rng.binomial(NH, H / NH) / NH, rng.binomial(NQ, Q / NQ) / NQ
            bs.append((fb - qb) / max(hb - qb, 1e-3))
        lo, hi = np.percentile(bs, [5, 95])
        return pd.Series(dict(n=len(g), fires=int(g.fires.sum()), fire_rate=round(f, 3), rockice_share=round(max(s, 0), 3),
                              ci90_lo=round(max(lo, 0), 3), ci90_hi=round(hi, 3)))
    t = X.groupby("m_bin").apply(share)
    pop = pd.read_csv(os.path.join(D, "population.csv"), index_col=0).population
    t["population"] = pop.reindex(t.index).values
    t["est_count"] = (t.rockice_share * t.population).round(0)
    X["month"] = pd.to_datetime(X.t_onset, utc=True, format="ISO8601").dt.tz_convert("US/Pacific").dt.month
    season = X.groupby(X.month.isin([6, 7, 8, 9, 10]).map({True: "Jun-Oct", False: "Nov-May"})).fires.mean().round(3)
    L = [f"catalog su since {I.T_START}, within {CAND_KM:.0f} km, located; infrasound arrival rule (>= {I.RULE_N} arrays within {I.RULE_S:.0f} s)",
         f"events tested (>= 3 infrasound arrays and a seismic trace): {len(X)}", t.to_string(),
         f"\nrule hit rate h = {H}/{NH}, false-alarm rate q = {Q}/{NQ} (C79); share = (fire_rate - q) / (h - q)",
         "\nfire rate by season (independent check: rock/ice falls should peak in the warm months)\n" + season.to_string()]
    open(os.path.join(OUT, "catalog_infra.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "fetch", "rule"])
    dict(sample=sample, fetch=fetch, rule=rule)[ap.parse_args().step]()
