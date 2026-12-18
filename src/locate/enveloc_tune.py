"""Can ENVELOC locate surface events better? Test the factors we control, without fooling ourselves (ledger C84).

Factors (everything else exactly as production: the same stored envelopes, days/<date>/env.npz, Cmin 0.5, L1 misfit)
  speed   constant 1.0 to 4.0 km/s in 0.5 steps instead of enveloc's layered S model (2.98 km/s at the top)
  topo    straight rays from the station (its elevation) to a node on the DEM surface, instead of a flat earth
  grid    'evt' = enveloc's own per-event extent (stations + 33%, 20 x 25 nodes) or 'fine' = fixed 0.4 km grid over
          the volcano (46.70-47.00 N, 121.98-121.50 W); one depth layer at the surface for both
  window  envelope from start - 10 s to start + 190 (production), + 100 or + 60 s
  plus 'prod' = enveloc defaults on the full window (reproduces the catalog), and prod on the shorter windows.

Reference sets
  tune  PNSN su with a real location (not on any picked station, <= 15 km from the summit; uncert/ref_true_loc_evids.csv,
        ledger C83), minus any event within 10 min of an ESEC event (the 2011 Nisqually rockfalls are in both)
  esec  ESEC events at Rainier (<= 20 km) with location uncertainty <= 1 km, matched to a catalog event
        (validate/matches_esec.csv): never used to choose anything

Choosing without overfitting (report): tune events split in two halves by day, 50 random splits; on each half the
config with the lowest median error among those locating >= 90% as many events as prod is chosen and scored on the other
half, on the events both it and prod located. The final config (chosen on all tune events) is then scored once on esec.

  ~/miniconda3/envs/surface/bin/python src/locate/enveloc_tune.py prep
  ~/miniconda3/envs/enveloc/bin/python src/locate/enveloc_tune.py run
  ~/miniconda3/envs/surface/bin/python src/locate/enveloc_tune.py report
Out: /data/wsd01/ak287/locate/tune/{events.pkl, dem.npz, results.csv}, data/locate/enveloc_tune.txt
"""
import os, sys, pickle, argparse, itertools, contextlib, io
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
W = "/data/wsd01/ak287/locate/tune"
DAYS = "/data/wsd01/ak287/locate/days"
U = "/data/wsd01/ak287/locate/uncert"
OUT = os.path.join(HERE, "..", "..", "data", "locate")
SUMMIT = (46.85194, -121.76009)
FS = 5.0
SPEEDS, TOPOS, GRIDS, WINS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], ["flat", "topo"], ["evt", "fine"], [190, 100, 60]
FINE = dict(lats=np.arange(46.70, 47.0001, 0.0036), lons=np.arange(-121.98, -121.4999, 0.0053))
DEM_BOX = (46.55, 47.15, -122.25, -121.30, 0.002)


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * 110.57, (lon1 - lon2) * 111.32 * np.cos(np.radians((lat1 + lat2) / 2)))


def configs():
    c = [dict(name="prod", grid="prod", v=None, topo=None, win=w) for w in WINS]
    c += [dict(name=f"{g}_{v}_{t}_{w}", grid=g, v=v, topo=t, win=w) for g, v, t, w in itertools.product(GRIDS, SPEEDS, TOPOS, WINS)]
    for x in c:
        if x["grid"] == "prod":
            x["name"] = f"prod_{x['win']}"
    return c


# ------------------------------------------------------------------ prep (surface env)
def envelopes(cat_id, t0):
    days = {(pd.Timestamp(t0) + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in (-1, 0, 1)}
    for d in sorted(days):
        f = os.path.join(DAYS, d, "env.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        tr = [(k.split("|")[1], float(k.split("|")[2]), z[k]) for k in z.files if k.split("|")[0] == cat_id]
        if tr:
            return tr
    return []


def prep():
    os.makedirs(W, exist_ok=True)
    R = pd.read_csv(os.path.join(U, "ref_pnsn.csv"), low_memory=False).drop_duplicates("evid")
    R["evid_s"] = R.evid.astype(str).str.replace("^(?!uw)", "uw", regex=True)
    T = R[R.evid_s.isin(pd.read_csv(os.path.join(U, "ref_true_loc_evids.csv")).evid) & R.cat_id.notna()]
    E = pd.read_csv("/home/ak287/surfcat/data/esec_loc/events.csv")
    M = pd.read_csv("/data/wsd01/ak287/validate/matches_esec.csv")[["eventid", "cat_id"]]
    E = E.merge(M, on="eventid", how="left")
    E["t0"] = E.start.astype(str)
    E["d"] = km(E.latitude, E.longitude, *SUMMIT)
    E = E[(E.d <= 20) & (E.locuncertKm <= 1)].copy()
    # ESEC events the validation match missed: the su/px catalog event starting closest to the ESEC start (-60..+120 s)
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label"])
    C = C[C.label.isin(["su", "px"])].sort_values("t_onset")
    ct = C.t_onset.astype("int64").to_numpy() / 1e9
    for i in E.index[E.cat_id.isna()]:
        t = pd.Timestamp(E.at[i, "start"], tz="UTC").value / 1e9
        k = np.flatnonzero((ct >= t - 60) & (ct <= t + 120))
        if len(k):
            E.at[i, "cat_id"] = C.id.iloc[k[np.argmin(np.abs(ct[k] - t))]]
    E = E[E.cat_id.notna()]
    et = pd.to_datetime(E.start, utc=True).astype("int64").to_numpy() / 1e9
    tt = pd.to_datetime(T.t0, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    near = np.abs(tt[:, None] - et[None, :]).min(1) < 600
    T = T[~near & ~T.cat_id.isin(E.cat_id)]
    ev = []
    for s, df, la, lo, t in [("tune", T, "lat", "lon", "t0"), ("esec", E, "latitude", "longitude", "t0")]:
        for r in df.itertuples():
            tr = envelopes(r.cat_id, getattr(r, t))
            ev.append(dict(set=s, id=r.cat_id, ref=str(getattr(r, "evid_s", getattr(r, "eventid", ""))), lat=getattr(r, la),
                           lon=getattr(r, lo), t0=str(getattr(r, t)), traces=tr))
    pickle.dump(ev, open(os.path.join(W, "events.pkl"), "wb"))
    n = pd.DataFrame([(e["set"], len(e["traces"]) >= 3) for e in ev], columns=["set", "env"]).value_counts()
    print(f"dropped {near.sum()} tune events near ESEC events"); print(n.to_string())
    sys.path.insert(0, "/home/ak287/surfcat/scripts")
    from esec_locate import elevation
    a, b, c, d, st = DEM_BOX
    lats, lons = np.arange(a, b, st), np.arange(c, d, st)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    np.savez_compressed(os.path.join(W, "dem.npz"), lats=lats, lons=lons, z=elevation(LA.ravel(), LO.ravel()).reshape(LA.shape))
    print("dem", LA.shape)


# ------------------------------------------------------------------ run (enveloc env)
_G = {}


def init():
    from scipy.interpolate import RegularGridInterpolator
    from pick_summit import STATIONS
    z = np.load(os.path.join(W, "dem.npz"))
    _G["dem"] = RegularGridInterpolator((z["lats"], z["lons"]), z["z"], bounds_error=False, fill_value=None)
    _G["sta"] = STATIONS


def locate(job):
    from obspy import Trace, Stream, UTCDateTime
    from obspy.core.util import AttribDict
    from enveloc.core import XCOR
    e, c = job
    st = Stream()
    for ns, off, data in sorted(e["traces"]):
        net, sta = ns.split(".")
        la, lo, el = _G["sta"][ns]
        tr = Trace(np.asarray(data, np.float64), header=dict(network=net, station=sta, channel="EHZ", sampling_rate=FS,
                                                            starttime=UTCDateTime(2000, 1, 1) + off))
        tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el)
        st += tr
    st = st.slice(None, UTCDateTime(2000, 1, 1) + c["win"])
    row = dict(set=e["set"], id=e["id"], config=c["name"], n=len(st))
    if len(st) < 3:
        return row
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if c["grid"] == "prod":
                XC = XCOR(st, plot=False, interact=False)
            else:
                if c["grid"] == "fine":
                    lats, lons = FINE["lats"], FINE["lons"]
                else:
                    la = np.array([t.stats.coordinates.latitude for t in st]); lo = np.array([t.stats.coordinates.longitude for t in st])
                    lats = np.linspace(la.min() - 0.33 * np.ptp(la), la.max() + 0.33 * np.ptp(la), 20)
                    lons = np.linspace(lo.min() - 0.33 * np.ptp(lo), lo.max() + 0.33 * np.ptp(lo), 25)
                XC = XCOR(st, plot=False, interact=False, phase_types=[f"{c['v']}kmps"],
                          grid_size=dict(lats=lats, lons=lons, deps=np.array([0.0])))
                LO, LA = np.meshgrid(lons, lats)
                zn = _G["dem"]((LA, LO)) / 1000 if c["topo"] == "topo" else 0 * LA
                for t in XC.traces:
                    h = km(LA, LO, t.stats.coordinates.latitude, t.stats.coordinates.longitude)
                    dz = zn - (t.stats.coordinates.elevation / 1000 if c["topo"] == "topo" else 0)
                    t.TT = (np.hypot(h, dz) / c["v"])[:, :, None]
            loc = XC.locate()
        row.update(lat=float(loc.latitude), lon=float(loc.longitude))
    except Exception as x:
        row.update(err=repr(x)[:80])
    return row


def run(procs):
    from multiprocessing import Pool
    ev = [e for e in pickle.load(open(os.path.join(W, "events.pkl"), "rb")) if len(e["traces"]) >= 3]
    out = os.path.join(W, "results.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out)
        done = set(zip(d.id, d.config))
    jobs = [(e, c) for c in configs() for e in ev if (e["id"], c["name"]) not in done]
    print(len(jobs), "jobs", flush=True)
    with Pool(procs, init) as p:
        buf = []
        for i, r in enumerate(p.imap_unordered(locate, jobs, chunksize=4)):
            buf.append(r)
            if len(buf) >= 500 or i == len(jobs) - 1:
                pd.DataFrame(buf).to_csv(out, mode="a", header=not os.path.exists(out), index=False); buf = []
                print(i + 1, "done", flush=True)


# ------------------------------------------------------------------ report (surface env)
def report():
    ev = pickle.load(open(os.path.join(W, "events.pkl"), "rb"))
    T = pd.DataFrame([{k: e[k] for k in ("set", "id", "lat", "lon", "t0")} for e in ev]).rename(columns={"lat": "tlat", "lon": "tlon"})
    D = pd.read_csv(os.path.join(W, "results.csv")).drop(columns="set").merge(T, on="id")
    D["err"] = km(D.lat, D.lon, D.tlat, D.tlon)
    D["day"] = D.t0.str[:10]
    D["year"] = D.t0.str[:4].astype(int)
    tune, esec = D[D.set == "tune"], D[D.set == "esec"]
    n_ev = {s: T[T.set == s].id.nunique() for s in ("tune", "esec")}
    P = tune.pivot_table(index="id", columns="config", values="err")
    day = tune.drop_duplicates("id").set_index("id").day.reindex(P.index)
    base = "prod_190"

    def pick(ids):
        cov0 = P.loc[ids, base].notna().sum()
        s = P.loc[ids].agg(["median", "count"]).T
        s = s[s["count"] >= 0.9 * cov0]
        return s["median"].idxmin()

    rng = np.random.default_rng(0)
    days = day.unique()
    held, chosen = [], []
    for k in range(50):
        half = set(rng.choice(days, len(days) // 2, replace=False))
        A = P.index[day.isin(half)]; B = P.index[~day.isin(half)]
        for tr_, te in ((A, B), (B, A)):
            c = pick(tr_); chosen.append(c)
            both = P.loc[te, list(dict.fromkeys([c, base]))].dropna()          # c may be prod itself
            held.append(dict(config=c, n=len(both), cov=P.loc[te, c].notna().mean(), cov_prod=P.loc[te, base].notna().mean(),
                             med=both[c].median(), med_prod=both[base].median()))
    H = pd.DataFrame(held)
    H["gain"] = H.med_prod - H.med
    final = pick(P.index)

    def summary(df, cfgs):
        g = df[df.config.isin(cfgs)].groupby("config")
        return pd.DataFrame(dict(located=g.err.count(), med=g.err.median(), p90=g.err.quantile(0.9))).reindex(cfgs).round(2)

    # one factor at a time, around the final config
    f = final.split("_")
    alt = {"speed (km/s)": [f"{f[0]}_{v}_{f[2]}_{f[3]}" for v in SPEEDS] if f[0] != "prod" else [],
           "terrain": [f"{f[0]}_{f[1]}_{t}_{f[3]}" for t in TOPOS] if f[0] != "prod" else [],
           "grid": [f"{g}_{f[1]}_{f[2]}_{f[3]}" for g in GRIDS] if f[0] != "prod" else [],
           "window (s after start)": [f"{f[0]}_{f[1]}_{f[2]}_{w}" if f[0] != "prod" else f"prod_{w}" for w in WINS]}
    # paired comparison on esec, bootstrap over events
    Q = esec.pivot_table(index="id", columns="config", values="err")
    both = Q[list(dict.fromkeys([final, base]))].dropna()
    bs = [np.median(both[final].to_numpy()[i]) - np.median(both[base].to_numpy()[i])
          for i in (rng.integers(0, len(both), len(both)) for _ in range(2000))]
    tb = P[list(dict.fromkeys([final, base]))].dropna()
    bt = [np.median(tb[final].to_numpy()[i]) - np.median(tb[base].to_numpy()[i])
          for i in (rng.integers(0, len(tb), len(tb)) for _ in range(2000))]
    era = tune[tune.config.isin([final, base])].assign(era=lambda x: np.where(x.year <= 2017, "2010-17 (8-10 stations)", "2018-25 (more stations)"))
    era = era.pivot_table(index=["era"], columns="config", values="err", aggfunc=["median", "count"]).round(2)

    L = [f"tune: {n_ev['tune']} PNSN su with a real location; esec: {n_ev['esec']} ESEC events (never used for choosing)",
         f"production (prod_190) on tune: located {P[base].notna().sum()}, median {P[base].median():.2f} km",
         "", "held-out choice (50 random day splits x 2 folds): config chosen on one half, scored on the other half",
         f"  chosen most often: {pd.Series(chosen).value_counts().head(5).to_dict()}",
         f"  held-out median error: chosen {H.med.median():.2f} km vs production {H.med_prod.median():.2f} km on the same events "
         f"(gain {H.gain.median():.2f} km; gain > 0 in {(H.gain > 0).mean():.0%} of folds)",
         f"  held-out coverage: chosen {H['cov'].median():.2f} vs production {H.cov_prod.median():.2f}",
         "", f"final config (chosen on all tune events): {final}",
         f"  tune, same events (n={len(tb)}): {tb[final].median():.2f} vs {tb[base].median():.2f} km; "
         f"difference 90% CI {np.percentile(bt, 5):.2f} to {np.percentile(bt, 95):.2f} km (in-sample)",
         f"  ESEC, same events (n={len(both)}): {both[final].median():.2f} vs {both[base].median():.2f} km; "
         f"difference 90% CI {np.percentile(bs, 5):.2f} to {np.percentile(bs, 95):.2f} km; located {Q[final].notna().sum()} vs {Q[base].notna().sum()}",
         "", "one factor at a time around the final config (tune, in-sample: describes, does not prove)"]
    for k, v in alt.items():
        if v:
            L += [f"  {k}", summary(tune, v).to_string()]
    L += ["", "by network era (tune)", era.to_string(),
          "", "ESEC per event (km)", Q[list(dict.fromkeys([base, final]))].join(esec.drop_duplicates("id").set_index("id")[["t0"]]).round(2).to_string()]
    s = "\n".join(L) + "\n"
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "enveloc_tune.txt"), "w").write(s)
    D.to_csv(os.path.join(OUT, "enveloc_tune_errors.csv"), index=False)
    print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "run", "report"])
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    {"prep": prep, "run": lambda: run(a.procs), "report": report}[a.step]()
