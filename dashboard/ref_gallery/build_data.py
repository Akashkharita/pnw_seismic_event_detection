"""Pack every reference rockfall, ice fall, snow avalanche and rock-ice avalanche for the Reference Gallery page (9 Dec 2026):
Rainier refs + all ESEC Cascades and Alps events with waveforms (record section there = the 1-3 three-component sites).

Per event (env_store refs; t0 = reference time):
  record section  every vertical station in full_net/wave_multi (sorted by distance), 1-20 Hz, t0 - 40 ... t0 + 200 s,
                  min/max per 0.1 s, int8 scaled to the trace peak; peak velocity in um/s (counts / sensitivity)
  spectrogram     highest-SNR of the 3 nearest stations, 0.5-25 Hz, 2.56-s windows every 0.64 s, dB relative to peak
  3-component     full_net/wave3c station (Z, N, E 1-20 Hz) with PhaseNet P/S probabilities ('instance' and 'volpick')
  infrasound      subtype/infra/<id>.npz (2020+ only), 1-10 Hz, min/max per 0.2 s; expected acoustic arrival at 343 m/s
  envelope        nearest-station 2-8 Hz 1-s envelope, log10, from first arrival - 20 s to + 200 s (0.5 s), for overlays
Metadata: env_store (class, source, location, elevation), refs.csv / NPS notes, ESEC v4 (name, type, volume, H, L,
location uncertainty, infrasound flag) matched by start time; features from audit/impulse, physics_lab, size_test,
pn_wide (audit/su3d) and the infrasound coherence table (subtype/infra/features.csv).
  ~/miniconda3/envs/surface/bin/python dashboard/ref_gallery/build_data.py
Out: dashboard/ref_gallery/{data.js, ev/<id>.json}
"""
import os, re, sys, io, json, base64, warnings
import numpy as np, pandas as pd
from PIL import Image
from scipy.signal import butter, sosfiltfilt, hilbert, spectrogram
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "source"))
W = "/data/wsd01/ak287/source/epoch"; SUB = "/data/wsd01/ak287/subtype"
GROUPS = ["rockfall", "ice fall", "snow avalanche"]
T0, T1, DT = -40.0, 200.0, 0.1
SUM = (46.8528, -121.7604); KX = 111.2 * np.cos(np.radians(SUM[0])); HALF = 13.0
TZ = "America/Los_Angeles"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def bp(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos"), x - np.mean(x))


def minmax(y, fs, off, dt=DT, scale=None):
    """min/max per dt bin over T0..T1 relative to t0 (off = t0 - trace start, s); NaN-free int8 pair scaled to the peak,
    or to `scale` (clipped) when given."""
    n = int(round((T1 - T0) / dt)); k = int(round(fs * dt)); i0 = int(round((off + T0) * fs))
    seg = np.full(n * k, np.nan); a, b = max(i0, 0), min(i0 + n * k, len(y))
    if b > a:
        seg[a - i0:b - i0] = y[a:b]
    seg = seg.reshape(n, k); lo, hi = np.nanmin(seg, 1), np.nanmax(seg, 1)
    pk = scale if scale else (np.nanmax(np.abs(np.r_[lo, hi])) if np.isfinite(np.r_[lo, hi]).any() else 1.0)
    q = lambda v: np.nan_to_num(np.round(v / pk * 127), nan=0).clip(-127, 127).astype(np.int8)
    return b64(np.stack([q(lo), q(hi)], 1).ravel()), float(pk)


def onset(z, fs, off):
    """pn_wide-style first arrival (2-20 Hz, 1-s envelope > 3 x noise for >= 1 s) and peak, seconds after t0; SNR dB."""
    y = bp(z, fs, 2.0, 20.0); n = max(1, int(fs)); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same")
    t = np.arange(len(y)) / fs - off; noise = float(np.median(e[(t >= -55) & (t < -10)])) + 1e-20
    sr = (t >= -30) & (t <= 150); ip = int(np.argmax(np.where(sr, e, -np.inf)))
    above = (e > 3 * noise) & (t >= -30) & (t <= t[ip]); run = np.convolve(above, np.ones(n), "same") >= n - 1; k = np.where(run)[0]
    return (float(t[k[0]]) if len(k) else float(t[ip])), float(t[ip]), float(20 * np.log10(e[ip] / noise))


def envelope(z, fs, off, tf):
    y = bp(z, fs, 2.0, 8.0); n = max(1, int(fs)); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same")
    t = np.arange(len(y)) / fs - off; g = np.arange(tf - 20, tf + 200, 0.5); v = np.interp(g, t, e, left=np.nan, right=np.nan)
    v = np.log10(v / np.nanmax(v)); return [None if not np.isfinite(x) else round(float(x), 2) for x in v]


def spec(z, fs, off):
    if fs != 100.0:
        z = np.interp(np.arange(0, len(z) / fs, 0.01), np.arange(len(z)) / fs, z); fs = 100.0
    f, t, S = spectrogram(z - z.mean(), fs=fs, nperseg=256, noverlap=192)
    t = t - off; m = (t >= T0) & (t <= T1); fm = (f >= 0.5) & (f <= 25)
    L = 10 * np.log10(S[np.ix_(fm, m)] + 1e-30); L = np.clip((L - (L.max() - 60)) / 60 * 255, 0, 255).astype(np.uint8)
    return dict(f=[round(float(f[fm][0]), 2), round(float(f[fm][-1]), 2)], t=[round(float(t[m][0]), 2), round(float(t[m][-1]), 2)],
                nf=int(fm.sum()), nt=int(m.sum()), img=b64(L[::-1].ravel()))      # rows: high f first


_PN = {}


def pickers(site, off):
    import obspy, torch, seisbench.models as sbm
    st = obspy.Stream([obspy.Trace(site["data"][k].astype(np.float32), header=dict(sampling_rate=site["fs"], channel=f"HH{c}", station="X", network="XX"))
                       for k, c in zip([0, 2, 1], "ZNE")])
    if site["fs"] != 100.0:
        st.resample(100.0)
    out = {}
    for w in ("instance", "volpick"):
        if w not in _PN:
            torch.set_num_threads(4); _PN[w] = sbm.PhaseNet.from_pretrained(w).eval()
        for a in _PN[w].annotate(st):
            ph = a.stats.channel.split("_")[-1]
            if ph in ("P", "S"):
                t = a.times() + (a.stats.starttime - st[0].stats.starttime) - off
                g = np.arange(T0, T1, 0.1); v = np.interp(g, t, a.data, left=0, right=0)
                out[f"{w}_{ph}"] = b64(np.round(v * 255).astype(np.uint8))
    return out


def meta():
    """Rainier refs (env_store; Nisqually 2011 ESEC rock falls = rock-ice avalanche), esec327 (fetched 9 Dec), ESEC Cascades
    and Alps (audit/esec_world, esec_alps; their earlier class mapping). ESEC v4 fields joined by Eid."""
    E = pd.read_csv(f"{W}/env_store/events.csv"); E = E[E.group.isin(GROUPS + ["Nisqually 2011"])].reset_index(drop=True)
    E["group"] = E.group.replace({"Nisqually 2011": "rock-ice avalanche"}); E["region"] = "Rainier"
    R = pd.read_csv(f"{SUB}/refs.csv", usecols=["id", "t1", "note"])
    M = pd.concat([pd.read_csv(f"{SUB}/mora/windows_v2.csv", usecols=["id", "t1", "note", "cat_M"]),
                   pd.read_csv(f"{SUB}/mora/events_timed.csv", usecols=["id", "note"])]).drop_duplicates("id")
    E = E.merge(pd.concat([R, M]).drop_duplicates("id"), on="id", how="left")
    X = pd.read_csv(f"{SUB}/esec_v4/Events.csv"); X["Eid"] = X.Eid.astype(str).str.strip(); X = X.set_index("Eid")
    x = X.loc["327"]
    E = pd.concat([E, pd.DataFrame([dict(id="esec327", group="ice fall", region="Rainier", lat=float(x.Latitude), lon=float(x.Longitude),
                                         t0=str(pd.Timestamp(x.StartTime, tz="UTC")), source="ESEC", note=f"{x.Name}; {x.Type}")])], ignore_index=True)
    cmap = {"avalanche": "snow avalanche", "fall": "rockfall", "rock-ice avalanche": "rock-ice avalanche", "ice avalanche": "ice fall"}
    for f, reg in (("esec_world", "Cascades"), ("esec_alps", "Alps")):
        e = pd.read_csv(f"{W}/audit/{f}/events.csv")
        ok = [os.path.exists(f"{W}/full_net/wave3c/{i}.npz") and len(np.load(f"{W}/full_net/wave3c/{i}.npz", allow_pickle=True)["sites"][0]) for i in e.id]
        e = e[np.array(ok, bool)]
        E = pd.concat([E, pd.DataFrame(dict(id=e.id, group=e.cls.map(cmap), region=reg, lat=e.lat, lon=e.lon, t0=e.t0, source="ESEC",
                                            note=e.name.str.strip() + "; " + e.type))], ignore_index=True)
    rows = []
    for r in E.itertuples():
        m = re.match(r"^esec[wA]?(\d+)$", r.id); x = X.loc[m.group(1)] if m and m.group(1) in X.index else None
        g = lambda k: None if x is None or pd.isna(x[k]) else x[k]
        rows.append(dict(id=r.id, esec_name=g("Name"), esec_type=g("Type"), volume=g("Volume"), H=g("H"), L=g("L"), loc_unc=g("LocUncert_km"),
                         esec_infra=None if g("Infrasound_detect") is None else str(g("Infrasound_detect")), esec_end=g("EndTime"),
                         place=None if x is None else str(x.StateProvince).strip() + ", " + str(x.Country).strip()))
    E = E.merge(pd.DataFrame(rows), on="id")
    for k in ("volume", "H", "L", "loc_unc"):
        E[k] = pd.to_numeric(E[k], errors="coerce")
    return E


def features():
    I = pd.read_parquet(f"{W}/audit/impulse/events.parquet")
    I = I[["id", "kurt_hi", "spike_frac_hi", "crest_hi", "n_imp_hi", "imp_rate_hi", "onset_jump_hi", "dur_s_hi", "p_max", "s_max", "sp_s"]]
    Pl = pd.read_parquet(f"{W}/physics_lab/events.parquet", columns=["id", "rise_bb_r", "dur_e_bb_r", "hf_816_24_r", "lf_12_24_r", "n_sta"])
    S = pd.read_csv(f"{W}/audit/size_test/events.csv", usecols=["id", "P", "rise", "size", "d_near", "dur_near"]).drop_duplicates("id")
    F = pd.read_csv(f"{SUB}/infra/features.csv", usecols=["id", "i_n_sta", "i_n_coh", "i_frac_coh", "i_coh_snr_db", "i_minus_s_db"])
    return I.merge(Pl, on="id", how="outer").merge(S, on="id", how="outer").merge(F, on="id", how="outer")


def _vertical(r, t0):
    """(station, dist km, lat, lon, counts per m/s or None, Z trace, fs, t0 - trace start) sorted by distance: wave_multi if it
    exists (Rainier), else the Z of each full_net/wave3c site (ESEC Cascades / Alps: 1-3 stations, no sensitivity)."""
    p = f"{W}/full_net/wave_multi/{r.id}.npz"
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True); off = (t0 - pd.Timestamp(str(z["start"]))).total_seconds()
        return [(str(z["stations"][i]), float(z["dist"][i]), float(z["lat"][i]), float(z["lon"][i]), float(z["scale"][i]),
                 np.asarray(z["data"][i], float), float(z["fs"][i]), off) for i in np.argsort(z["dist"]) if str(z["channel"][i]).endswith("Z")]
    sites = np.load(f"{W}/full_net/wave3c/{r.id}.npz", allow_pickle=True)["sites"][0]
    return [(k, float(s["d_km"]), None, None, None, s["data"][0].astype(float), float(s["fs"]), (t0 - pd.Timestamp(s["start"])).total_seconds())
            for k, s in sorted(sites.items(), key=lambda kv: kv[1]["d_km"])]


def one(r):
    t0 = pd.Timestamp(r.t0); rec, near = [], []
    for sta, dk, la, lo, sc, x, fs, off in _vertical(r, t0):
        if len(x) < (off + 60) * fs or np.allclose(x, 0):
            continue
        y = bp(x, fs, 1.0, 20.0); d, pk = minmax(y, fs, off)
        try:
            tf, tp, snr = onset(x, fs, off)
        except Exception:
            tf = tp = snr = np.nan
        rec.append(dict(sta=sta, d=round(dk, 2), lat=None if la is None else round(la, 5), lon=None if lo is None else round(lo, 5),
                        pk=None if sc is None else round(pk / sc * 1e6, 3), tf=round(tf, 1), tp=round(tp, 1), snr=round(snr, 1), mm=d))
        if len(near) < 3:
            near.append((snr, x, fs, len(rec) - 1, off))
    out = dict(id=r.id, rec=rec)
    if near:
        snr, x, fs, k, off = max(near, key=lambda v: v[0] if np.isfinite(v[0]) else -99)
        out["spec"] = dict(sta=rec[k]["sta"], d=rec[k]["d"], **spec(x, fs, off))
        nr = near[0]; ns = rec[nr[3]]
        env = envelope(nr[1], nr[2], nr[4], ns["tf"] if np.isfinite(ns["tf"]) else 0.0)
    else:
        env = None
    p3 = f"{W}/full_net/wave3c/{r.id}.npz"
    sites = np.load(p3, allow_pickle=True)["sites"][0] if os.path.exists(p3) else {}
    if sites:                                                     # some events have no 3-component station in reach
        sta, s = min(sites.items(), key=lambda kv: kv[1]["d_km"]); o3 = (t0 - pd.Timestamp(s["start"])).total_seconds()
        comp = {}
        for k, c in zip([0, 2, 1], "ZNE"):
            comp[c], pk = minmax(bp(s["data"][k].astype(float), s["fs"], 1.0, 20.0), s["fs"], o3)
        out["c3"] = dict(sta=sta, d=round(float(s["d_km"]), 2), comp=comp, prob=pickers(s, o3))
    pi = f"{SUB}/infra/{r.id}.npz"
    if os.path.exists(pi):
        q = np.load(pi, allow_pickle=True); oi = (t0 - pd.Timestamp(str(q["start"]))).total_seconds(); tr = []
        for i in np.argsort(q["dist"]):                               # every array; scaled to 5 x pre-event noise (clipped), so a
            x = np.asarray(q["data"][i], float); fs = float(q["fs"][i])   # weak arrival is not hidden by one loud transient
            if len(x) < 10 * fs or np.allclose(x, 0):
                continue
            y = bp(x, fs, 1.0, 10.0); t = np.arange(len(y)) / fs - oi; nz = float(np.std(y[(t >= -115) & (t < -45)])) or 1.0
            d, pk = minmax(y, fs, oi, dt=0.2, scale=5 * nz)
            tr.append(dict(sta=str(q["stations"][i]), d=round(float(q["dist"][i]), 2), mm=d))
        out["infra"] = tr
    return out, env


def basemap():
    z = np.load("/data/wsd01/ak287/locate/tune/dem.npz"); la, lo, H = z["lats"], z["lons"], z["z"]
    if la[0] > la[-1]:
        la, H = la[::-1], H[::-1]
    dl, dk = HALF / 111.2, HALF / KX
    h = H[np.ix_((la >= SUM[0] - dl) & (la <= SUM[0] + dl), (lo >= SUM[1] - dk) & (lo <= SUM[1] + dk))]
    Wd = 560; h = np.asarray(Image.fromarray(h.astype(np.float32)).resize((Wd, Wd), Image.BICUBIC), float)[::-1]
    px = 2 * HALF * 1000 / Wd; gy, gx = np.gradient(h, px)
    slope = np.arctan(np.hypot(gx, gy) * 1.4); aspect = np.arctan2(-gx, gy)
    hs = np.clip(np.sin(np.radians(40)) * np.cos(slope) + np.cos(np.radians(40)) * np.sin(slope) * np.cos(np.radians(315) - aspect), 0, 1)
    e = np.clip(h, 0, 4400) / 4400
    ramp = lambda st, v: np.stack([np.interp(v, [s[0] for s in st], [s[1][c] for s in st]) for c in range(3)], -1)
    out = {}
    for name, st, a, b in (("light", [(0, (200, 208, 196)), (0.45, (210, 210, 200)), (0.62, (232, 235, 238)), (1, (252, 253, 255))], 0.6, 1.06),
                           ("dark", [(0, (30, 37, 40)), (0.45, (44, 50, 54)), (0.62, (70, 78, 86)), (1, (120, 130, 142))], 0.5, 1.2)):
        im = ramp(st, e) * (a + (b - a) * hs)[..., None]
        c = (np.floor(h / 500) != np.floor(np.roll(h, 1, 0) / 500)) | (np.floor(h / 500) != np.floor(np.roll(h, 1, 1) / 500))
        im[c] *= 0.9 if name == "light" else 1.15
        bb = io.BytesIO(); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(bb, "JPEG", quality=80, optimize=True)
        out[name] = "data:image/jpeg;base64," + base64.b64encode(bb.getvalue()).decode()
    return out


ALT = json.load(open(f"{HERE}/alt_locs.json")) if os.path.exists(f"{HERE}/alt_locs.json") else {}  # other location estimates


def patch_alt():
    """Refresh only the alt_loc fields in data.js (no waveform rebuild)."""
    txt = open(f"{HERE}/data.js").read(); data = json.loads(txt[len("window.REF="):-1])
    for e in data["events"]:
        e.pop("alt_loc", None)
        if e["id"] in ALT: e["alt_loc"] = ALT[e["id"]]
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":")) + ";")
    print("alt_loc set for", sorted(ALT))


def main():
    E = meta().merge(features(), on="id", how="left"); os.makedirs(f"{HERE}/ev", exist_ok=True)
    evs, stas = [], {}
    for r in E.itertuples():
        d, env = one(r)
        json.dump(d, open(f"{HERE}/ev/{r.id}.json", "w"), separators=(",", ":"))
        for s in d["rec"]:
            if s["lat"] is not None:
                stas[s["sta"]] = (s["lat"], s["lon"])
        t = pd.Timestamp(r.t0); rec = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else (round(v, 4) if isinstance(v, float) else v))
                                       for k, v in r._asdict().items() if k not in ("Index",)}
        rain = r.region == "Rainier"; tz = "Europe/Zurich" if r.region == "Alps" else TZ
        rec.update(t_utc=t.strftime("%Y-%m-%d %H:%M:%S"), t_local=t.tz_convert(tz).strftime("%Y-%m-%d %H:%M %Z"),
                   x=round(float((r.lon - SUM[1]) * KX), 2) if rain else None, y=round(float((r.lat - SUM[0]) * 111.2), 2) if rain else None,
                   d_summit=round(float(np.hypot((r.lon - SUM[1]) * KX, (r.lat - SUM[0]) * 111.2)), 2) if rain else None, env=env,
                   d_near=d["rec"][0]["d"] if d["rec"] else rec.get("d_near"),
                   tf_near=d["rec"][0]["tf"] if d["rec"] else None, has_infra="infra" in d, n_rec=len(d["rec"]))
        if r.id in ALT: rec["alt_loc"] = ALT[r.id]
        rec.pop("t0", None); evs.append(rec); print(r.id, len(d["rec"]), "stations", "infra" in d, flush=True)
    st = [[k, round(float((v[1] - SUM[1]) * KX), 2), round(float((v[0] - SUM[0]) * 111.2), 2)] for k, v in stas.items()]
    data = dict(events=evs, stations=st, half=HALF, base=basemap(), win=[T0, T1, DT])
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":"), default=str).replace("NaN", "null") + ";")
    print(len(evs), "events", os.path.getsize(f"{HERE}/data.js") // 1024, "KB data.js",
          sum(os.path.getsize(f"{HERE}/ev/{f}") for f in os.listdir(f"{HERE}/ev")) // 1024, "KB ev/", "GALLERY_DONE")


if __name__ == "__main__":
    patch_alt() if sys.argv[1:] == ["altloc"] else main()
