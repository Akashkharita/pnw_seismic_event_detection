"""Live dashboard of the relabel and location runs: dashboard/live/index.html, rebuilt every pass of run_live.sh.

Each pass
  labels     classifies every relabel day finished since the last pass with the deployed event model (the model and
             features of relabel_stream.py label: qxn+amp+pick, trained on events before 2021, bad spans dropped),
             cached per day in LIVE/labels/<date>.csv; days after 2022 use the 2010-22 station check only
  locations  slims every new days/<date>/locations.csv of the location run (src/locate) into LIVE/loc.pkl
  PNSN       PNSN events usable for labels (eq <= 75 km, px 20-100 km, su <= 20 km; validate_catalog.py) matched to
             catalog_v2 events once (most member peaks in t0-30 .. t0+120 s), cached in LIVE/pnsn_match.csv; a match
             counts only when the catalog onset fits the P travel time (aggregate)
  progress   appends the three runs' day counts to LIVE/progress.csv (rates and ETAs)
and writes the aggregates into template.html.

    ~/miniconda3/envs/surface/bin/python dashboard/live/update.py
"""
import os, sys, io, json, math, base64, datetime, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src", "retrain"))
LIVE = "/data/wsd01/ak287/live"
RELABEL = "/data/wsd01/ak287/relabel"
LOC = "/data/wsd01/ak287/locate"
EN = "/data/wsd01/ak287/event_net"
CAT = os.path.join(ROOT, "data", "catalog_v2")
CL = ["eq", "px", "su"]
DAY0, DAY1 = "2010-01-01", "2026-01-01"                    # relabel range (inclusive)
LOC_STAGE1_END = "2022-12-31"                              # location run part 1; 2023-25 starts after the relabel run
SUMMIT = (46.85194, -121.76009)
METHODS = ["onset_median", "centroid_median", "a4", "analyst", "env_onset", "enveloc", "env_peak", "env_centroid",
           "amp_max_snr2", "amp_max"]
CROP = dict(lon0=-122.16, lon1=-121.36, lat0=46.6, lat1=47.1)     # training_data/build.py: 22 km ring plus a margin
BOX = dict(lon0=-122.45, lon1=-121.05, lat0=46.45, lat1=47.25)
Z, CELL = 11, 0.006                                        # map cell, degrees of latitude (~0.67 km)
COLS = ["q_eq_mean", "q_eq_vote", "q_px_mean", "q_px_vote", "q_su_mean", "q_su_vote", "q_eq_top3", "q_px_top3",
        "q_su_top3", "top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share",
        "sp_med", "p_slowness", "p_corr"]


def km(la, lo, la0=SUMMIT[0], lo0=SUMMIT[1]):
    return np.hypot((np.asarray(la) - la0) * 111.2, (np.asarray(lo) - lo0) * 111.2 * np.cos(np.radians(la0)))


def days_done(d, flag="DONE"):
    p = os.path.join(d, "days")
    return sorted(x for x in os.listdir(p) if os.path.exists(os.path.join(p, x, flag))) if os.path.isdir(p) else []


# ---------------------------------------------------------------- labels
_M = {}


def model():
    f = os.path.join(LIVE, "model.pkl")
    if not os.path.exists(f):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from event_net import event_feats
        e = event_feats(EN, "v13")
        tr = e[e.split == "train"]; y = tr.cls.map(CL.index)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
            tr[COLS], y, sample_weight=1 / y.map(y.value_counts()))
        pd.to_pickle(clf, f)
    return pd.read_pickle(f)


def label_day(day):
    from event_net import event_feats
    if "clf" not in _M:
        _M["clf"] = model()
    d, out = os.path.join(RELABEL, "days", day), os.path.join(LIVE, "labels", day + ".csv")
    q = os.path.join(d, "qxn.csv")
    if not os.path.exists(q) or os.path.getsize(q) < 2:
        pd.DataFrame().to_csv(out, index=False)
        return day, 0
    e = event_feats(d, "v13")
    p = _M["clf"].predict_proba(e[COLS])
    e[["id", "tref", "v2_label", "n_sta", "n_snr10", "top_d_summit", "local_hour", "weekday"]].assign(
        label=np.array(CL)[p.argmax(1)], **{f"p_{c}": p[:, i].round(4) for i, c in enumerate(CL)}).to_csv(out, index=False)
    return day, len(e)


def update_labels():
    todo = [d for d in days_done(RELABEL) if not os.path.exists(os.path.join(LIVE, "labels", d + ".csv"))]
    model()
    t = time.time()
    with mp.get_context("spawn").Pool(int(os.environ.get("LIVE_PROCS", 6))) as p:
        for k, _ in enumerate(p.imap_unordered(label_day, todo, chunksize=4)):
            if k % 500 == 0:
                print("labels", k, len(todo), f"{time.time() - t:.0f} s", flush=True)
    f = os.path.join(LIVE, "labels.pkl")
    old = pd.read_pickle(f) if os.path.exists(f) else pd.DataFrame(columns=["day"])
    t_old = os.path.getmtime(f) if os.path.exists(f) else 0
    LD = os.path.join(LIVE, "labels")
    files = set(x[:-4] for x in os.listdir(LD))
    redone = {d for d in files if os.path.getmtime(os.path.join(LD, d + ".csv")) > t_old}   # days rerun since the cache
    old = old[old.day.isin(files - redone)]                                                   # and days taken back
    have = set(old.day)
    new = []
    for d in sorted(files - have):
        x = os.path.join(LIVE, "labels", d + ".csv")
        x = pd.read_csv(x) if os.path.getsize(x) > 2 else pd.DataFrame(dict(id=[None]))
        new.append(x.assign(day=d))
    lab = pd.concat([old] + new, ignore_index=True) if new else old
    if new:
        lab.to_pickle(f)
    return lab[lab.id.notna()]


# ---------------------------------------------------------------- locations
LOC_KEEP = ["id"] + [f"{m}_{k}" for m in METHODS for k in ("lat", "lon")] + \
           ["onset_median_n_methods", "onset_median_spread_km", "a4_boot_med_km", "analyst_orid"]


def slim(day):
    f = os.path.join(LOC, "days", day, "locations.csv")
    x = pd.read_csv(f, usecols=lambda c: c in LOC_KEEP)
    return x.assign(day=day)


def update_locs():
    f = os.path.join(LIVE, "loc.pkl")
    old = pd.read_pickle(f) if os.path.exists(f) else pd.DataFrame(columns=["day"])
    have = set(old.day)
    todo = [d for d in sorted(os.listdir(os.path.join(LOC, "days")))
            if d not in have and os.path.exists(os.path.join(LOC, "days", d, "locations.csv"))]
    if todo:
        with mp.get_context("spawn").Pool(int(os.environ.get("LIVE_PROCS", 6))) as p:
            new = p.map(slim, todo, chunksize=16)
        old = pd.concat([old] + new, ignore_index=True)
        old.to_pickle(f)
    return old


# ---------------------------------------------------------------- PNSN
def pnsn_match():
    f = os.path.join(LIVE, "pnsn_match.csv")
    if os.path.exists(f):
        return pd.read_csv(f).assign(t=lambda x: pd.to_datetime(x.t, utc=True, format="ISO8601"))
    P = pd.read_csv(os.path.join(LIVE, "pnsn.csv"))                          # data/label_rules/pnsn_labels.pkl
    P["t"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
    use = ((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "px") & (P.dist >= 20) & (P.dist <= 100)) | \
          ((P.etype == "su") & (P.dist <= 20))
    P = P[use & (P.t < pd.Timestamp("2026-01-02", tz="UTC"))].reset_index(drop=True)
    m = pd.read_csv(os.path.join(CAT, "members.csv.gz"), usecols=["event_id", "tp"]).sort_values("tp")
    E = pd.read_csv(os.path.join(CAT, "events.csv"), usecols=["event_id", "n_sta"]).set_index("event_id").n_sta
    tp, eid = m.tp.values, m.event_id.values
    out = []
    for t0 in P.t.astype("int64").values / 1e9:
        i, j = np.searchsorted(tp, t0 - 30), np.searchsorted(tp, t0 + 120, side="right")
        if j == i:
            out.append(-1); continue
        c = pd.Series(eid[i:j]).value_counts()
        out.append(int(E.loc[c[c == c.max()].index].idxmax()))
    P["event_id"] = out
    P["id"] = np.where(P.event_id >= 0, "v2_" + P.event_id.astype(str), None)
    P.to_csv(f, index=False)
    return P


# ---------------------------------------------------------------- progress
def progress():
    f = os.path.join(LIVE, "progress.csv")
    now = pd.Timestamp.now(tz="UTC")
    lab_days = days_done(RELABEL)
    ext = days_done(LOC)
    locd = days_done(LOC, "locations.csv")
    row = dict(t=now.isoformat(), relabel=len(lab_days), relabel_last=lab_days[-1] if lab_days else "",
               extract=len(ext), extract_last=ext[-1] if ext else "", located=len(locd), located_last=locd[-1] if locd else "")
    pd.DataFrame([row]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
    h = pd.read_csv(f, parse_dates=["t"])
    n_all = len(pd.date_range(DAY0, DAY1))
    n_s1 = len(pd.date_range(DAY0, LOC_STAGE1_END))
    stages = []
    for key, name, total, note in [
            ("relabel", "QuakeXNet + pickers on every catalog event (relabel run)", n_all, "2010 – 2025"),
            ("extract", "Location inputs: picks, envelopes, AmpLoc amplitudes", n_s1, "part 1: 2010 – 2022"),
            ("located", "Locations, every method", n_s1, "part 1: 2010 – 2022")]:
        r = h[h.t >= now - pd.Timedelta(6, "h")]
        rate = None
        if len(r) >= 2 and (r.t.iloc[-1] - r.t.iloc[0]).total_seconds() > 1800:
            rate = (r[key].iloc[-1] - r[key].iloc[0]) / ((r.t.iloc[-1] - r.t.iloc[0]).total_seconds() / 3600)
        done = int(row[key])
        eta = (now + pd.Timedelta((total - done) / rate, "h")).strftime("%Y-%m-%d %H:%M UTC") if rate and rate > 0 and done < total else None
        stages.append(dict(key=key, name=name, note=note, done=done, total=total, last=row[key + "_last"],
                           rate=round(rate, 1) if rate else None, eta=eta))
    hist = h.set_index("t")[["relabel", "extract", "located"]].resample("1h").last().dropna().reset_index()
    return stages, dict(t=hist.t.dt.strftime("%Y-%m-%dT%H:%MZ").tolist(), **{k: hist[k].astype(int).tolist() for k in ["relabel", "extract", "located"]})


# ---------------------------------------------------------------- aggregates
def counts(x, by):
    return {str(k): [int(v) for v in g.label.value_counts().reindex(CL, fill_value=0)] for k, g in x.groupby(by)}


def basemap():
    from PIL import Image
    tx = lambda lon: (lon + 180) / 360 * 2 ** Z * 256
    ty = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * 2 ** Z * 256
    ox, oy = int(tx(BOX["lon0"]) / 256) * 256, int(ty(BOX["lat1"]) / 256) * 256
    x0, x1, y0, y1 = int(tx(CROP["lon0"])), int(tx(CROP["lon1"])), int(ty(CROP["lat1"])), int(ty(CROP["lat0"]))
    bm = {}
    for name in ["light", "dark"]:
        im = Image.open(os.path.join(HERE, "..", "web", f"basemap_{name}.jpg")).crop((x0 - ox, y0 - oy, x1 - ox, y1 - oy))
        b = io.BytesIO(); im.save(b, "JPEG", quality=72, optimize=True, progressive=True)
        bm[name] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    bm["geo"] = dict(z=Z, px0=x0, py0=y0, w=x1 - x0, h=y1 - y0, summit=SUMMIT)
    from pick_summit import STATIONS
    bm["stations"] = [dict(s=k, lat=v[0], lon=v[1]) for k, v in STATIONS.items()]
    return bm


def aggregate(lab, loc, P):
    D = {}
    lab = lab.copy()
    lab["t"] = pd.to_datetime(lab.tref, utc=True, format="ISO8601")
    lab["pmax"] = lab[["p_eq", "p_px", "p_su"]].max(1)
    lab["ym"] = lab.t.dt.strftime("%Y-%m")
    D["n"] = int(len(lab))
    D["by_label"] = dict(zip(CL, [int(v) for v in lab.label.value_counts().reindex(CL, fill_value=0)]))
    D["span"] = [lab.day.min(), lab.day.max()] if len(lab) else None
    D["monthly"] = counts(lab, "ym")
    D["monthly_v2"] = {k: [int(v) for v in g.v2_label.value_counts().reindex(CL, fill_value=0)] for k, g in lab.groupby("ym")}
    days = pd.Series(pd.to_datetime(lab.day.unique())).dt.strftime("%Y-%m").value_counts()
    D["days_in_month"] = {k: int(v) for k, v in days.items()}           # labelled days per month (partial months)
    # seasonal: per calendar month, events per labelled day, by class
    lab["m"] = lab.t.dt.month
    dpm = pd.Series(pd.to_datetime(lab.day.unique())).dt.month.value_counts()
    D["season"] = {int(m): [round(v / dpm[m], 3) for v in g.label.value_counts().reindex(CL, fill_value=0)] for m, g in lab.groupby("m")}
    D["hour"] = {int(h): [int(v) for v in g.label.value_counts().reindex(CL, fill_value=0)] for h, g in lab.groupby("local_hour")}
    D["weekday"] = {int(h): [int(v) for v in g.label.value_counts().reindex(CL, fill_value=0)] for h, g in lab.groupby("weekday")}
    D["v2_vs_new"] = {a: {b: int(((lab.v2_label == a) & (lab.label == b)).sum()) for b in CL} for a in CL}
    bins = np.linspace(1 / 3, 1, 9)
    D["conf_bins"] = [round(b, 3) for b in bins]
    D["conf"] = {c: np.histogram(lab.pmax[lab.label == c], bins)[0].astype(int).tolist() for c in CL}
    D["yearly_conf"] = {str(y): {c: round(float((g.pmax[g.label == c] < 0.6).mean()), 3) if (g.label == c).any() else None for c in CL}
                        for y, g in lab.groupby(lab.t.dt.year)}

    # locations
    L = lab.merge(loc.drop(columns="day"), on="id", how="inner")
    D["loc_n"] = int(len(L))
    D["loc_days"] = int(loc.day.nunique()) if len(loc) else 0
    D["loc_span"] = [loc.day.min(), loc.day.max()] if len(loc) else None
    cov = {}
    for m in METHODS:
        if f"{m}_lat" in L:
            cov[m] = {c: round(float(L.loc[L.label == c, f"{m}_lat"].notna().mean()), 3) if (L.label == c).any() else None for c in CL}
            cov[m]["all"] = round(float(L[f"{m}_lat"].notna().mean()), 3) if len(L) else None
    D["coverage"] = cov
    D["coverage_year"] = {str(y): {c: round(float(g.loc[g.label == c, "onset_median_lat"].notna().mean()), 3) if (g.label == c).any() else None
                                   for c in CL} for y, g in L.groupby(L.t.dt.year)} if "onset_median_lat" in L else {}
    # map cells (lat/lon index on a CELL grid inside CROP), per method and class, plus distance from summit
    grid = {}
    dist = {}
    dbins = np.arange(0, 31, 1.0)
    D["dist_bins"] = dbins.tolist()
    for m in ["onset_median", "centroid_median", "a4", "enveloc", "amp_max_snr2"]:
        if f"{m}_lat" not in L:
            continue
        x = L.dropna(subset=[f"{m}_lat"])
        grid[m], dist[m] = {}, {}
        for c in CL:
            g = x[x.label == c]
            la, lo = g[f"{m}_lat"].to_numpy(), g[f"{m}_lon"].to_numpy()
            inside = (lo >= CROP["lon0"]) & (lo < CROP["lon1"]) & (la >= CROP["lat0"]) & (la < CROP["lat1"])
            iy = ((la[inside] - CROP["lat0"]) / CELL).astype(int)
            ix = ((lo[inside] - CROP["lon0"]) / (CELL / np.cos(np.radians(SUMMIT[0])))).astype(int)
            cells = pd.Series(1, index=pd.MultiIndex.from_arrays([ix, iy])).groupby(level=[0, 1]).size() if inside.any() else pd.Series(dtype=int)
            grid[m][c] = dict(cells=[[int(a), int(b), int(n)] for (a, b), n in cells.items()], n=int(len(g)), outside=int((~inside).sum()))
            d = km(la, lo)
            dist[m][c] = dict(h=np.histogram(np.clip(d, 0, 29.99), dbins)[0].astype(int).tolist(), med=round(float(np.median(d)), 2) if len(d) else None)
    D["grid"], D["dist"] = grid, dist
    D["cell"] = dict(dlat=CELL, dlon=CELL / np.cos(np.radians(SUMMIT[0])), lat0=CROP["lat0"], lon0=CROP["lon0"])
    if "onset_median_lat" in L:
        x = L.dropna(subset=["onset_median_lat"])
        x = x.assign(d=km(x.onset_median_lat, x.onset_median_lon))
        D["dist_year"] = {str(y): {c: round(float(g.d[g.label == c].median()), 2) if (g.label == c).sum() >= 20 else None for c in CL}
                          for y, g in x.groupby(x.t.dt.year)}

    # PNSN
    P = P.copy()
    P["day"] = P.t.dt.strftime("%Y-%m-%d")
    labelled = set(lab.day)
    Pd = P[P.day.isin(labelled)]
    Pd = Pd.merge(lab[["id", "label", "v2_label", "p_eq", "p_px", "p_su", "t"]].rename(columns={"t": "t_onset"}), on="id", how="left")
    # a match counts only if the catalog onset fits the PNSN origin plus the P travel time (8 km depth, 6 km/s; su:
    # the origin), -8 .. +12 s: half of all random 150 s windows hold some catalog event (src/retrain/coverage_diag.py)
    dt = (Pd.t_onset - Pd.t).dt.total_seconds()
    tp = np.where(Pd.etype == "su", 0, np.hypot(Pd.dist.fillna(0), 8) / 6.0)
    off = ~((dt >= tp - 8) & (dt <= tp + 12))
    Pd.loc[off, ["id", "label", "v2_label"]] = np.nan
    Pd["year"] = Pd.t.dt.year
    D["pnsn_n"] = int(len(Pd))
    D["pnsn_year"] = {}
    for y, g in Pd.groupby("year"):
        D["pnsn_year"][str(y)] = {c: dict(n=int((g.etype == c).sum()),
                                          matched=round(float(g.id[g.etype == c].notna().mean()), 3) if (g.etype == c).any() else None,
                                          agree=round(float((g.label[g.etype == c] == c).mean()), 3) if (g.etype == c).any() else None,
                                          agree_v2=round(float((g.v2_label[g.etype == c] == c).mean()), 3) if (g.etype == c).any() else None)
                                  for c in CL}
    conf = {}
    for name, g in [("2010-20 (training years)", Pd[Pd.year <= 2020]), ("2021-25 (after training)", Pd[Pd.year >= 2021])]:
        conf[name] = {t: dict(n=int((g.etype == t).sum()), **{p: int(((g.etype == t) & (g.label == p)).sum()) for p in CL + ["none"]})
                      for t in CL} if len(g) else None
        for t in CL:
            if conf[name]:
                conf[name][t]["none"] = int(((g.etype == t) & g.label.isna()).sum())
    D["pnsn_conf"] = conf
    # location error against PNSN locations: eq within 22 km of the summit, su (analyst-pick locations)
    Q = Pd.merge(loc.drop(columns="day"), on="id", how="inner")
    err = {}
    for t, sel in [("eq", (Q.etype == "eq") & (Q.dist <= 22)), ("su", Q.etype == "su")]:
        q = Q[sel]
        err[t] = {"n": int(len(q))}
        for m in METHODS:
            if f"{m}_lat" not in q:
                continue
            z = q.dropna(subset=[f"{m}_lat"])
            e = np.hypot((z[f"{m}_lat"].to_numpy() - z.lat.to_numpy()) * 111.2,
                         (z[f"{m}_lon"].to_numpy() - z.lon.to_numpy()) * 111.2 * np.cos(np.radians(z.lat.to_numpy())))
            err[t][m] = dict(n=int(len(z)), share=round(len(z) / len(q), 3) if len(q) else None,
                             med=round(float(np.median(e)), 2) if len(e) else None,
                             p75=round(float(np.percentile(e, 75)), 2) if len(e) else None,
                             h=np.histogram(np.clip(e, 0, 19.99), np.arange(0, 21, 1.0))[0].astype(int).tolist() if len(e) else [])
    D["pnsn_err"] = err
    return D


def main():
    t = time.time()
    lab = update_labels()
    loc = update_locs()
    P = pnsn_match()
    stages, hist = progress()
    D = aggregate(lab, loc, P)
    D.update(stages=stages, hist=hist, built=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))
    bmf = os.path.join(LIVE, "basemap.json")
    if not os.path.exists(bmf):
        json.dump(basemap(), open(bmf, "w"))
    html = open(os.path.join(HERE, "template.html")).read()
    html = html.replace("/*__DATA__*/", json.dumps(D, separators=(",", ":"))).replace("/*__BASEMAP__*/", open(bmf).read())
    tmp = os.path.join(HERE, ".index.html.tmp")
    open(tmp, "w").write(html)
    os.replace(tmp, os.path.join(HERE, "index.html"))
    print(datetime.datetime.utcnow().strftime("%H:%M"), f"{len(lab)} labelled, {len(loc)} located rows,",
          f"{len(html) / 1e6:.1f} MB, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
