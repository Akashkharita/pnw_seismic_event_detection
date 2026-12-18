"""Sentinel-1 radar before/after check of surface events (10 Dec 2026; follows the failed Sentinel-2 check C75).

Radar sees through cloud and does not depend on sun angle. Fresh debris (avalanche, rock or ice on snow) is rougher than
the surface it covers, so backscatter rises where it lands (avalanche-debris mapping, e.g. Eckerstorfer et al.).

Images: Sentinel-1 RTC (gamma0, VV + VH, 10 m) from Microsoft Planetary Computer (anonymous SAS token, no login).
Rainier is seen from 4 relative orbits (asc 64, 137; desc 13, 115), each every 12 days (6 days to Dec 2021).

Per event and orbit:
  event pair    last image <= MAXGAP days before t0, first image <= MAXGAP days after (same orbit, same geometry)
  control pairs the same orbit's previous pair and next pair (same season, no target event), and the event pair's dates
                shifted by -1 and +1 year (nearest same-orbit images): 4 controls
  change        d = 10 log10(post / pre), mean of VV and VH, pixels valid in both (gamma0 > -28 dB, not radar shadow)
  score         share of pixels within R km of the event with d > +3 dB minus that share in the rest of a 6 x 6 km box
                (a whole-scene change from wet snow or new snow moves both alike)
  rank          event score above all 4 controls? Under no visible deposit P = 1/5 per orbit.
  event-level p = binomial on orbits (k of n beat all controls, p0 = 0.2); group-level: total k of n orbits vs 0.2.
Pre-registered rule: catalog candidates are interpreted only if the ESEC positive controls (known events with
locations) beat their controls clearly more often than 1 in 5.

Groups:
  control   ESEC Rainier rockfall / ice fall / snow avalanche / debris flow since 2015 (location given, R = 0.75 km)
  heard     loud8 heard su with a joint seismic + infrasound fix, 12 largest M (R = 1.5 km)
  long      long su (> 70 s) since 2015, 12 largest M, catalog location (R = 1.5 km)

  ~/miniconda3/envs/surface/bin/python src/subtype/s1_check.py
Out: /data/wsd01/ak287/subtype/s1_check/{pairs.csv, events.csv, summary.txt, png/<id>.png}
"""
import os, sys, json, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import binomtest
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

O = "/data/wsd01/ak287/subtype/s1_check"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
MAXGAP, BOX_KM, THR, FLOOR = 13, 6.0, 3.0, -28.0
N_CAND = 12
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4"); os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")


def targets():
    import feasibility as F
    R = pd.read_csv(os.path.join(F.W, "refs.csv")); R["t0"] = pd.to_datetime(R.t0, utc=True, format="ISO8601")
    c = R[(R.volcano == "Rainier") & R.cls.isin(F.MASS) & (R.source == "ESEC") & (R.t0 >= "2015-01-01")]
    T = [dict(id=r.id, group="control", cls=r.cls, t0=r.t0, lat=r.lat, lon=r.lon, R=0.75, M=np.nan, note=r.note) for r in c.itertuples()]
    HPE = pd.read_parquet("/data/wsd01/ak287/subtype/infra_scan/heard_profile/events.parquet", columns=["id", "M", "t"])
    J = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/loud8/joint/locs.csv")
    J = J[~J.joint_edge.astype(bool) & J.joint_lat.notna()].merge(HPE, on="id").sort_values("M", ascending=False).head(N_CAND)
    T += [dict(id=r.id, group="heard", cls="heard su", t0=pd.Timestamp(r.t), lat=r.joint_lat, lon=r.joint_lon, R=1.5, M=r.M, note="joint fix")
          for r in J.itertuples()]
    L = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/long70/events.csv"); L["t0"] = pd.to_datetime(L.t0, utc=True, format="ISO8601")
    L = L[L.t0 >= "2015-01-01"].sort_values("M", ascending=False).head(N_CAND)
    T += [dict(id=r.id, group="long", cls=f"long su {r.dur:.0f} s", t0=r.t0, lat=r.lat, lon=r.lon, R=1.5, M=r.M, note=r.sector)
          for r in L.itertuples()]
    return T


def catalog():
    import pystac_client, planetary_computer as pc
    return pystac_client.Client.open(STAC, modifier=pc.sign_inplace)


def search(cat, lat, lon, t0, t1):
    s = cat.search(collections=["sentinel-1-rtc"], intersects={"type": "Point", "coordinates": [lon, lat]},
                   datetime=f"{t0:%Y-%m-%d}/{t1:%Y-%m-%d}")
    return [dict(t=pd.Timestamp(i.datetime), orbit=i.properties["sat:relative_orbit"], vv=i.assets["vv"].href, vh=i.assets["vh"].href)
            for i in s.items() if "vv" in i.assets and "vh" in i.assets]


def read(href, lat, lon):
    import rasterio
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    with rasterio.open(href) as ds:
        tr = Transformer.from_crs(4326, ds.crs, always_xy=True); x, y = tr.transform(lon, lat); h = BOX_KM * 500
        a = ds.read(1, window=from_bounds(x - h, y - h, x + h, y + h, ds.transform), boundless=True, fill_value=0).astype(float)
    a[a <= 0] = np.nan
    return 10 * np.log10(a)


def pair_score(pre, post, lat, lon, Rkm):
    dv = [read(post[p], lat, lon) - read(pre[p], lat, lon) for p in ("vv", "vh")]
    a = [read(pre["vv"], lat, lon), read(post["vv"], lat, lon)]
    n = min(x.shape[0] for x in dv + a), min(x.shape[1] for x in dv + a)
    dv = [x[:n[0], :n[1]] for x in dv]; a = [x[:n[0], :n[1]] for x in a]
    d = (dv[0] + dv[1]) / 2
    ok = np.isfinite(d) & (a[0] > FLOOR) & (a[1] > FLOOR)
    yy, xx = np.mgrid[:n[0], :n[1]]; cy, cx = (n[0] - 1) / 2, (n[1] - 1) / 2
    rk = np.hypot(yy - cy, xx - cx) * BOX_KM / n[0]
    near, far = ok & (rk <= Rkm), ok & (rk > Rkm + 0.5)
    if near.sum() < 200 or far.sum() < 1000:
        return np.nan, np.nan, d
    s = np.mean(d[near] > THR) - np.mean(d[far] > THR)
    return s, float(np.nanmean(d[near]) - np.nanmean(d[far])), d


def one(tg):
    f = os.path.join(O, "rows", f"{tg['id']}.json")
    if os.path.exists(f):
        return json.load(open(f))
    try:
        rows = _one(tg)
    except Exception as e:
        print("FAIL", tg["id"], repr(e)[:200], flush=True); return []
    json.dump(rows, open(f, "w"), default=str); return rows


def _one(tg):
    cat = catalog(); t0, lat, lon = tg["t0"], tg["lat"], tg["lon"]
    S = search(cat, lat, lon, t0 - pd.Timedelta(days=40), t0 + pd.Timedelta(days=40))
    Y = {k: search(cat, lat, lon, t0 + pd.DateOffset(years=k) - pd.Timedelta(days=30), t0 + pd.DateOffset(years=k) + pd.Timedelta(days=30))
         for k in (-1, 1)}
    rows, best = [], None
    for orb in sorted({s["orbit"] for s in S}):
        q = sorted([s for s in S if s["orbit"] == orb], key=lambda s: s["t"])
        pre = [s for s in q if s["t"] < t0 and (t0 - s["t"]).days <= MAXGAP]
        post = [s for s in q if s["t"] > t0 and (s["t"] - t0).days <= MAXGAP]
        if not pre or not post:
            continue
        i0, i1 = q.index(pre[-1]), q.index(post[0])
        pairs = [("event", q[i0], q[i1])]
        if i0 >= 1:
            pairs.append(("prev", q[i0 - 1], q[i0]))
        if i1 + 1 < len(q):
            pairs.append(("next", q[i1], q[i1 + 1]))
        for k, yy in Y.items():
            z = sorted([s for s in yy if s["orbit"] == orb], key=lambda s: s["t"])
            a = [s for s in z if s["t"] <= q[i0]["t"] + pd.DateOffset(years=k)]; b = [s for s in z if s["t"] >= q[i1]["t"] + pd.DateOffset(years=k)]
            if a and b:
                pairs.append((f"year{k:+d}", a[-1], b[0]))
        for kind, p, s in pairs:
            try:
                sc, md, d = pair_score(p, s, lat, lon, tg["R"])
            except Exception as e:
                sc, md, d = np.nan, np.nan, None; print("read fail", tg["id"], orb, kind, repr(e)[:120], flush=True)
            rows.append(dict(id=tg["id"], group=tg["group"], orbit=orb, kind=kind, pre=p["t"], post=s["t"], score=sc, mdiff=md))
            if kind == "event" and d is not None and (best is None or (np.isfinite(sc) and sc > best[0])):
                best = (sc, orb, p["t"], s["t"], d)
    if best is not None:
        png(tg, best)
    print("done", tg["id"], tg["group"], len(rows), flush=True)
    return rows


def png(tg, best):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sc, orb, a, b, d = best; n = d.shape[0]; ext = [-BOX_KM / 2, BOX_KM / 2, -BOX_KM / 2, BOX_KM / 2]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(d, cmap="RdBu_r", vmin=-6, vmax=6, extent=ext, origin="upper"); plt.colorbar(im, ax=ax, label="post - pre (dB)")
    t = np.linspace(0, 2 * np.pi, 100); ax.plot(tg["R"] * np.cos(t), tg["R"] * np.sin(t), c="k", lw=1)
    ax.set_title(f"{tg['id']} {tg['cls']}  {tg['t0']:%Y-%m-%d}\norbit {orb}: {a:%m-%d} -> {b:%m-%d}, score {sc:+.3f}", fontsize=9)
    ax.set_xlabel("km E"); ax.set_ylabel("km N"); fig.tight_layout()
    fig.savefig(os.path.join(O, "png", f"{tg['id']}.png"), dpi=110); plt.close(fig)


def main():
    os.makedirs(os.path.join(O, "png"), exist_ok=True); os.makedirs(os.path.join(O, "rows"), exist_ok=True)
    T = targets(); print(len(T), "targets", pd.Series([t["group"] for t in T]).value_counts().to_dict(), flush=True)
    with ThreadPoolExecutor(8) as ex:
        P = pd.DataFrame([r for rows in ex.map(one, T) for r in rows])
    P.to_csv(os.path.join(O, "pairs.csv"), index=False)
    E = []
    for (i, orb), g in P.groupby(["id", "orbit"]):
        ev = g[g.kind == "event"].score.iloc[0]; c = g[g.kind != "event"].score.dropna()
        if not np.isfinite(ev) or len(c) < 2:
            continue
        E.append(dict(id=i, group=g.group.iloc[0], orbit=orb, ev=ev, n_ctl=len(c), beats_all=bool(ev > c.max()),
                      p0=1 / (len(c) + 1), excess=ev - c.median()))
    E = pd.DataFrame(E); meta = pd.DataFrame(T)[["id", "cls", "t0", "M", "note"]]
    ev = E.groupby(["id", "group"]).agg(n_orb=("orbit", "size"), k=("beats_all", "sum"), p0=("p0", "mean"),
                                         best_excess=("excess", "max"), med_excess=("excess", "median")).reset_index().merge(meta, on="id")
    ev["p"] = [binomtest(int(r.k), int(r.n_orb), r.p0, alternative="greater").pvalue for r in ev.itertuples()]
    ev.to_csv(os.path.join(O, "events.csv"), index=False)
    with open(os.path.join(O, "summary.txt"), "w") as f:
        for g, x in E.groupby("group"):
            k, n, p0 = int(x.beats_all.sum()), len(x), x.p0.mean()
            f.write(f"{g}: orbits where the event pair beats all its controls {k}/{n} (chance {p0:.2f}), "
                    f"binomial p {binomtest(k, n, p0, alternative='greater').pvalue:.3g}; median excess {x.excess.median():+.4f}; "
                    f"events with p<0.05: {(ev[ev.group == g].p < 0.05).sum()}/{(ev.group == g).sum()}\n")
        f.write("\n" + ev.sort_values(["group", "p"]).to_string(index=False) + "\n")
    print(open(os.path.join(O, "summary.txt")).read()); print("S1_DONE")


if __name__ == "__main__":
    main()
