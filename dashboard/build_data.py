"""Build dashboard data (data.json) + hillshade basemap (basemap.jpg)."""
import glob, io, json, math, os, sqlite3, ast
import numpy as np, pandas as pd, requests
from PIL import Image

REPO = "/home/ak287/pnw_seismic_event_detection"
OUT = os.path.dirname(os.path.abspath(__file__))
SUMMIT = (46.85194, -121.76009)
BOX = dict(lon0=-122.45, lon1=-121.05, lat0=46.45, lat1=47.25)
Z = 11


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def parse_sta(s):
    s = str(s).strip("[]").replace("'", " ").replace('"', " ").replace(",", " ")
    return [x for x in s.split() if x]


# ---------------- master catalog (detections) ----------------
mc = pd.read_parquet(f"{REPO}/data/master_catalog.parquet",
                     columns=["most_common_class", "year", "month", "hour", "num_stations",
                              "stations", "high_confidence", "low_confidence", "mean_max"])
classes = ["su", "eq", "px"]
years = list(range(2010, 2026))
det_year = {c: [int(((mc.most_common_class == c) & (mc.year == y)).sum()) for y in years] for c in classes}
su = mc[mc.most_common_class == "su"]
det_month = {c: mc[mc.most_common_class == c].groupby("month").size().reindex(range(1, 13), fill_value=0).tolist() for c in classes}
det_hour = {c: mc[mc.most_common_class == c].groupby("hour").size().reindex(range(24), fill_value=0).tolist() for c in classes}
nsta_hist = {c: mc[mc.most_common_class == c].num_stations.clip(upper=15).value_counts().reindex(range(3, 16), fill_value=0).tolist() for c in classes}
conf = {c: dict(high=int(mc[mc.most_common_class == c].high_confidence.sum()),
                low=int(mc[mc.most_common_class == c].low_confidence.sum()),
                n=int((mc.most_common_class == c).sum())) for c in classes}
mm_bins = np.round(np.arange(0.5, 1.0001, 0.025), 3)
mmax = {c: np.histogram(mc[mc.most_common_class == c].mean_max, bins=mm_bins)[0].tolist() for c in classes}

ex = mc[["stations", "year", "most_common_class"]].explode("stations")
sta_tot = ex.groupby("stations").size()
sta_su = ex[ex.most_common_class == "su"].groupby("stations").size()
sta_year = ex[ex.most_common_class == "su"].groupby(["stations", "year"]).size().unstack(fill_value=0).reindex(columns=years, fill_value=0)
del ex

# ---------------- ENVELOC ----------------
ev = pd.read_csv(f"{REPO}/data/catalog_output/enveloc_located_all.csv")
ev["t"] = pd.to_datetime(ev.rounded_start, utc=True, format="ISO8601")
ev = ev.sort_values("t").reset_index(drop=True)
ev["stl"] = ev.detecting_stations.map(parse_sta)

# ---------------- stations ----------------
sti = []
for ln in open(f"{REPO}/src/amploc-1.0.0/data/rainier/staInfo_rainier.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    nslc, lat, lon, el = ln.split()[:4]
    net, sta = nslc.split(".")[:2]
    sti.append((sta, net, float(lat), float(lon), float(el)))
sti = pd.DataFrame(sti, columns=["sta", "net", "lat", "lon", "elev"]).drop_duplicates("sta")
con = sqlite3.connect(f"{REPO}/src/amploc-1.0.0/data/rainier/amp_rainier.db")
dbst = pd.read_sql("select sta,net,lat,lon,elev from stations", con).drop_duplicates("sta")
extra = pd.DataFrame([("B941","PB",46.9868,-122.2190,151),("CLEV","ZU",46.8494,-121.7418,3740),
    ("CS1","ZU",46.8709,-121.7324,2900),("CS2","ZU",46.8699,-121.7370,2960),("CS3","ZU",46.8695,-121.7387,2990),
    ("CS4","ZU",46.8686,-121.7385,3020),("ELBE","CC",46.76645,-122.19329,386),("GSM","UW",47.20388,-121.79604,1325),
    ("PUPY","UW",46.49542,-122.14613,816),("STOR","UW",47.1881,-121.9888,272),("TRON","CC",46.9977,-122.1753,253),
    ("WATCH","UW",46.5707,-121.98712,1463),("WPEQ","UW",46.61328,-121.40449,1807)], columns=sti.columns)
st = pd.concat([sti, dbst[~dbst.sta.isin(sti.sta)], extra])
st = st.drop_duplicates("sta")
names = set(sta_tot.index) | set(st.sta)
st = st[st.sta.isin(names)].copy()
missing = sorted(set(sta_tot.index) - set(st.sta))
print("stations w/o coords:", missing)
ev_used = pd.Series([s for l in ev.stl for s in l]).value_counts()

# ---------------- AMPLOC ----------------
a = pd.read_sql("select event_key,latitude,longitude,start_time,n_sta,gap,residual,freq,snr_thresh "
                "from amp_loc where amp_method_id=120", con)
rl = pd.concat([pd.read_csv(f) for f in glob.glob(f"{REPO}/src/full_sweep_run_log.w*.csv")])
rl["key"] = (pd.to_datetime(rl.rounded_start, utc=True, format="ISO8601").dt.floor("s")
             - pd.Timedelta(seconds=5)).dt.strftime("%Y-%m-%d %H:%M:%S")
rl = rl.drop_duplicates("event_id", keep="last")
status_counts = rl.status.value_counts().to_dict()
a = a.merge(rl[["key", "event_id"]], left_on="start_time", right_on="key", how="inner")
dE = (a.longitude - SUMMIT[1]) * 111.32 * math.cos(math.radians(SUMMIT[0]))
dN = (a.latitude - SUMMIT[0]) * 111.19
a["edge"] = ((dE.abs() >= 14.5) | (dN.abs() >= 14.5)).astype(int)
a["good"] = ((a.n_sta >= 5) & (a.gap <= 200)).astype(int)
best = (a.sort_values(["good", "n_sta", "gap", "residual"], ascending=[False, False, True, False])
          .groupby("event_id", as_index=False).first())
print("amploc rows joined", len(a), "events", len(best), "good", best.good.sum())

# stations used by the chosen amploc solutions
keys = best.event_key.astype(int).tolist()
con.execute("create temp table k(event_key integer primary key)")
con.executemany("insert into k values (?)", [(k,) for k in keys])
la = pd.read_sql("select l.event_key, s.scnl from loc_to_amp l join k on k.event_key=l.event_key "
                 "join station_amp_loc s on s.amp_key=l.amp_key", con)
la["sta"] = la.scnl.str.split(".").str[0]
amp_sta = la.groupby("event_key").sta.apply(lambda s: sorted(set(s)))
amp_used = la.drop_duplicates(["event_key", "sta"]).sta.value_counts()

st["ndet"] = st.sta.map(sta_tot).fillna(0).astype(int)
st["nsu"] = st.sta.map(sta_su).fillna(0).astype(int)
st["nenv"] = st.sta.map(ev_used).fillna(0).astype(int)
st["namp"] = st.sta.map(amp_used).fillna(0).astype(int)
st["dist"] = hav(SUMMIT[0], SUMMIT[1], st.lat, st.lon).round(1)
st = st.sort_values("ndet", ascending=False).reset_index(drop=True)
sidx = {s: i for i, s in enumerate(st.sta)}
yrs = [sta_year.loc[s].tolist() if s in sta_year.index else [0] * len(years) for s in st.sta]

# ---------------- pack events (binary) ----------------
ev = ev.merge(best[["event_id", "event_key", "latitude", "longitude", "n_sta", "gap", "freq",
                    "snr_thresh", "residual", "edge", "good"]], on="event_id", how="left")
ev["sep"] = hav(ev.enveloc_latitude, ev.enveloc_longitude, ev.latitude, ev.longitude)
t0 = pd.Timestamp("2010-01-01", tz="UTC")
assert len(st) <= 64
def mask(lst):
    m = 0
    for s in lst:
        if s in sidx: m |= 1 << sidx[s]
    return m
has = ev.latitude.notna().values
amp_m = np.array([mask(amp_sta.get(int(k), [])) if h else 0 for k, h in zip(ev.event_key.fillna(-1), has)], dtype=np.uint64)
env_m = np.array([mask(l) for l in ev.stl], dtype=np.uint64)
N = len(ev)
def i16(x): return np.round(x).astype(np.int16)
cols = [
    ("id", ev.event_id.str.replace("MR", "").astype(np.int32).values),
    ("t", (ev.t - t0).dt.total_seconds().round().astype(np.int32).values),
    ("em_lo", (env_m & 0xFFFFFFFF).astype(np.uint32)), ("em_hi", (env_m >> 32).astype(np.uint32)),
    ("am_lo", (amp_m & 0xFFFFFFFF).astype(np.uint32)), ("am_hi", (amp_m >> 32).astype(np.uint32)),
    ("elat", i16((ev.enveloc_latitude.values - SUMMIT[0]) * 1e4)),
    ("elon", i16((ev.enveloc_longitude.values - SUMMIT[1]) * 1e4)),
    ("alat", i16(np.nan_to_num((ev.latitude.values - SUMMIT[0]) * 1e4))),
    ("alon", i16(np.nan_to_num((ev.longitude.values - SUMMIT[1]) * 1e4))),
    ("gap", np.nan_to_num(ev.gap.values, nan=999).astype(np.int16)),
    ("c", (ev.most_common_class == "px").astype(np.uint8).values),
    ("ns", ev.num_stations.clip(upper=255).astype(np.uint8).values),
    ("has", has.astype(np.uint8)),
    ("ans", np.nan_to_num(ev.n_sta.values).astype(np.uint8)),
    ("f", np.nan_to_num(ev.freq.values).astype(np.uint8)),
    ("snr", np.nan_to_num(ev.snr_thresh.values * 10).round().astype(np.uint8)),
    ("r2", np.nan_to_num(ev.residual.values * 100).round().astype(np.uint8)),
    ("edge", np.nan_to_num(ev.edge.values).astype(np.uint8)),
]
layout, off, buf = [], 0, io.BytesIO()
for name, arr in cols:
    bts = np.ascontiguousarray(arr).tobytes()
    layout.append([name, str(arr.dtype), off]); buf.write(bts); off += len(bts)
open(f"{OUT}/events.bin", "wb").write(buf.getvalue())
print("events.bin MB", off / 1e6, "N", N)

sep = ev.sep.dropna()
sep_good = ev.sep[(ev.good == 1)].dropna()
sb = np.arange(0, 30.5, 1.0)
env_d = ev.dist_from_summit_km
amp_d = hav(SUMMIT[0], SUMMIT[1], ev.latitude, ev.longitude)
db_ = np.arange(0, 40.5, 1.0)

stats = dict(
    years=years, classes=classes, det_year=det_year, det_month=det_month, det_hour=det_hour,
    nsta_hist=nsta_hist, conf=conf, mmax_bins=mm_bins.tolist(), mmax=mmax,
    total=int(len(mc)), su_total=int(len(su)),
    env_total=int(len(ev)), env_su=int((ev.most_common_class == "su").sum()),
    env_px=int((ev.most_common_class == "px").sum()),
    env_year={c: ev[ev.most_common_class == c].groupby("year").size().reindex(years, fill_value=0).tolist() for c in ["su", "px"]},
    amp_status={k: int(v) for k, v in status_counts.items()}, amp_attempted=int(len(rl)),
    amp_events=int(int(has.sum())), amp_good=int((ev.good == 1).sum()),
    amp_rows=int(len(a)),
    amp_year=ev[has].groupby("year").size().reindex(years, fill_value=0).tolist(),
    amp_good_year=ev[ev.good == 1].groupby("year").size().reindex(years, fill_value=0).tolist(),
    amp_freq={str(int(k)): int(v) for k, v in ev.freq.value_counts().items()},
    amp_edge=int(ev.edge.sum()),
    sep_bins=sb.tolist(), sep_all=np.histogram(sep.clip(upper=30), bins=sb)[0].tolist(),
    sep_good=np.histogram(sep_good.clip(upper=30), bins=sb)[0].tolist(),
    sep_q={k: [round(float(np.percentile(s, p)), 2) for p in (25, 50, 75)] + [round(float((s < 5).mean() * 100), 1)]
           for k, s in (("all", sep), ("good", sep_good))},
    dist_bins=db_.tolist(),
    dist_env=np.histogram(env_d.clip(upper=40), bins=db_)[0].tolist(),
    dist_amp=np.histogram(amp_d.dropna().clip(upper=40), bins=db_)[0].tolist(),
    dist_med=[round(float(env_d.median()), 2), round(float(amp_d.median()), 2)],
    amp_nsta=ev.n_sta[has].clip(upper=15).value_counts().reindex(range(1, 16), fill_value=0).tolist(),
    gap_hist=np.histogram(ev.gap[has], bins=np.arange(0, 361, 30))[0].tolist(),
)

S = dict(sta=st.sta.tolist(), net=st.net.tolist(), lat=st.lat.round(4).tolist(),
         lon=st.lon.round(4).tolist(), elev=st.elev.round(0).astype(int).tolist(),
         ndet=st.ndet.tolist(), nsu=st.nsu.tolist(), nenv=st.nenv.tolist(),
         namp=st.namp.tolist(), dist=st.dist.tolist(), yrs=yrs)

# ---------------- basemap ----------------
def tx(lon): return (lon + 180) / 360 * 2 ** Z
def ty(lat):
    r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** Z
x0, x1 = int(tx(BOX["lon0"])), int(tx(BOX["lon1"]))
y0, y1 = int(ty(BOX["lat1"])), int(ty(BOX["lat0"]))
H = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
for x in range(x0, x1 + 1):
    for y in range(y0, y1 + 1):
        r = requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{x}/{y}.png", timeout=30)
        im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(np.float32)
        H[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
np.save(f"{OUT}/elev.npy", H)
geo = dict(z=Z, x0=x0, y0=y0, w=H.shape[1], h=H.shape[0], summit=SUMMIT,
           emin=float(H.min()), emax=float(H.max()))

json.dump(dict(stats=stats, S=S, geo=geo, N=N, layout=layout),
          open(f"{OUT}/data.json", "w"), separators=(",", ":"))
print("data.json MB", os.path.getsize(f"{OUT}/data.json") / 1e6)
