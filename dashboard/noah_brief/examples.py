"""Real worked examples for the Noah brief: four PNSN-matched events run through stage 1 exactly as the catalog did.

For each event: 3-component data of every associated station (pnwstore), the stage-1 probabilities of every 100 s window
(GPUDetector, same weights and preprocessing as the catalog detection run), the exact model-input spectrograms of every
window at the focus station, a Z display trace, and the stage-2 result from catalog_v3.csv. Also a hillshade for the map.
Writes examples.json, read by build.py.
Run: ~/miniconda3/envs/surface/bin/python dashboard/noah_brief/examples.py
"""
import os, sys, json, gzip, base64, warnings
import numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "../../src"))
warnings.filterwarnings("ignore")
import torch, obspy
from obspy import UTCDateTime
from daily_detection_gpu import GPUDetector, clean_stream, CLASSES, IN_SAMPLES, FS
from detect import smooth_moving_avg
from pnwstore import WaveformClient

CAT = "/data/wsd01/ak287/catalog_v3/catalog_v3.csv"
PNSN = "/data/wsd01/ak287/live/pnsn.csv"
DEM = "/data/wsd01/ak287/validate/dem_z10_164_166_359_361.npy"   # z10 tiles x 164-166, y 359-361, 256 px each
SUMMIT = (46.85194, -121.76009)
PRE, POST, PAD = 200.0, 250.0, 60.0    # display span around the onset; extra data so edge windows exist
DISP_DT = 0.2                          # display trace: min/max per 0.2 s
EX = [
    dict(key="su", evid="61663391", eid=287550, title="Rockfall / ice fall near the summit",
         note="Emergent onset, no clear P or S, shaking for about a minute."),
    dict(key="eq", evid="uw61699007", eid=307917, title="Earthquake 14 km from the summit",
         note="Sharp P, clear S, short coda."),
    dict(key="px", evid="61509296", eid=226815, title="Quarry blast 35 km away",
         note="Mid-afternoon on a weekday, as quarry blasts are."),
    dict(key="hard", evid="uw61749687", eid=329236, title="Small summit earthquake the model calls a surface event",
         note="One of the 5–7% of nearby earthquakes that the catalog labels surface event."),
]


def b64(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def km(la1, lo1, la2, lo2):
    return float(np.hypot((la2 - la1) * 111.2, (lo2 - lo1) * 111.2 * np.cos(np.radians(la1))))


def fetch(client, net, sta, t0, t1):
    st = client.get_waveforms(network=net, station=sta, channel="*", location="*", starttime=t0, endtime=t1)
    for band in ("HH", "BH", "EH"):
        s = st.select(channel=band + "?")
        if len({tr.stats.channel[-1] for tr in s}) >= 1 and len(s):
            return clean_stream(s), band
    return obspy.Stream(), None


def display_trace(st, t0, t1):
    z = st.select(component="Z")
    if not len(z):
        return None, None
    tr = z[0].copy()
    tr.detrend("linear"); tr.taper(0.02); tr.filter("bandpass", freqmin=1, freqmax=20, corners=4, zerophase=True)
    tr.trim(t0, t1, pad=True, fill_value=0)
    x = tr.data.astype(np.float64)
    k = int(round(DISP_DT * tr.stats.sampling_rate)); n = len(x) // k
    x = x[: n * k].reshape(n, k)
    mx, mn = x.max(1), x.min(1)
    s = max(np.abs(mx).max(), np.abs(mn).max(), 1e-12)
    q = np.stack([np.round(mn / s * 127), np.round(mx / s * 127)], 1).astype(np.int8)
    return b64(q), float(s)


def main():
    cat = pd.read_csv(CAT).set_index("event_id")
    pn = pd.read_csv(PNSN).set_index("evid")
    sta_xy = {s["id"]: (s["lat"], s["lon"]) for s in json.load(open(os.path.join(H, "../helicorder/data/meta.json")))["stations"]}
    det = GPUDetector(device="cuda")
    client = WaveformClient()
    out = []
    for ex in EX:
        c = cat.loc[ex["eid"]]; p = pn.loc[ex["evid"]]
        t_on = UTCDateTime(c.onset_utc)
        t0, t1 = t_on - PRE, t_on + POST
        ev_lat, ev_lon = (c.lat, c.lon) if ex["key"] == "su" else (p.lat, p.lon)
        stations = []
        for ns in c.stations.split(","):
            net, sta = ns.split(".")
            st, band = fetch(client, net, sta, t0 - PAD, t1 + PAD)
            if not len(st):
                print(ex["key"], ns, "no data"); continue
            res = det.annotate(st)
            if not res:
                print(ex["key"], ns, "no windows"); continue
            tc, P = res[0] if len(res) == 1 else max(res, key=lambda r: len(r[1]))
            tcs = np.array([float(tc - t_on) + 10.0 * i for i in range(len(P))])
            keep = (tcs >= -PRE) & (tcs <= POST)
            Ps = np.stack([smooth_moving_avg(P[:, i].astype(np.float64)) for i in range(4)], 1)
            near = keep & (tcs >= -20) & (tcs <= 100)
            ci = [CLASSES.index(k) for k in ("eq", "px", "su")]
            j = np.argmax(Ps[near][:, ci].max(1)); kk = int(np.argmax(Ps[near][j, ci]))
            vote = dict(cls=["eq", "px", "su"][kk], p=round(float(Ps[near][j, ci[kk]]), 3), t=float(tcs[near][j]))
            disp, amp = display_trace(st, t0, t1)
            la, lo = sta_xy.get(ns, (np.nan, np.nan))
            stations.append(dict(id=ns, band=band, lat=la, lon=lo, d=round(km(ev_lat, ev_lon, la, lo), 1),
                                 tc=[round(t, 1) for t in tcs[keep]],
                                 p=np.round(P[keep][:, [CLASSES.index(k) for k in ("eq", "px", "no", "su")]], 3).tolist(),
                                 ps=np.round(Ps[keep][:, [CLASSES.index(k) for k in ("eq", "px", "no", "su")]], 3).tolist(),
                                 vote=vote, disp=disp, amp=amp, st=st))
            print(ex["key"], ns, band, len(P), vote, flush=True)
        stations.sort(key=lambda s: s["d"])
        # focus stations: the nearest 3-component station that voted the catalog label, and the nearest that voted otherwise;
        # for each, the exact model-input spectrograms of every window
        three = [s for s in stations if len({tr.stats.channel[-1] for tr in s["st"]}) >= 3]
        focs = [next(s for s in three if s["vote"]["cls"] == c.label)]
        other = [s for s in three if s["vote"]["cls"] != c.label]
        focs += other[:1]
        focus = []
        for foc in focs:
            focus.append(spectrograms(det, foc, t_on, ex["key"]))
        for s in stations:
            del s["st"]
        out.append(dict(key=ex["key"], title=ex["title"], note=ex["note"], onset=str(t_on)[:19],
                        pnsn=dict(evid=ex["evid"], type=p.etype, mag=None if pd.isna(p.mag) else float(p.mag),
                                  lat=float(p.lat), lon=float(p.lon), dist=round(float(p.dist), 1)),
                        cat=dict(label=c.label, tier=c.tier, n_sta=int(c.n_sta), M=float(c.M),
                                 p=dict(su=float(c.p_su), eq=float(c.p_eq), px=float(c.p_px)),
                                 lat=None if pd.isna(c.lat) else float(c.lat), lon=None if pd.isna(c.lon) else float(c.lon),
                                 loc_basis=c.loc_basis),
                        ev=dict(lat=float(ev_lat), lon=float(ev_lon)), pre=PRE, post=POST, dt=DISP_DT,
                        stations=stations,
                        focus=focus))
    json.dump(dict(examples=out, map=hillshade()), open(os.path.join(H, "examples.json"), "w"), separators=(",", ":"))
    print("EXAMPLES_DONE", os.path.getsize(os.path.join(H, "examples.json")) / 1e6, "MB")


def spectrograms(det, foc, t_on, key):
    st = foc["st"].copy(); st.merge(-1); det.resample_stream(st)
    m = det.model
    comp_dict, _ = m._build_comp_dict(st, True)
    g = m._grouping.group_stream(st, strict=False, min_length_s=(IN_SAMPLES - 1) / FS, comp_dict=comp_dict)[0]
    gt0, block, _ = m.stream_to_array(g, {"stride": 500, "sampling_rate": FS})
    x = torch.tensor(block, dtype=torch.float32, device="cuda").unfold(-1, IN_SAMPLES, 500).permute(1, 0, 2).contiguous()
    with torch.no_grad():
        spec = det.preprocess(x)                                        # (W, 3, F, T) exactly what the CNN takes in
        pr = torch.softmax(m(spec), -1).cpu().numpy(); spec = spec.cpu().numpy()
    wstart = np.array([float(gt0 - t_on) + 10.0 * i for i in range(len(spec))])
    keep = (wstart + 50 >= -PRE) & (wstart + 50 <= POST)
    spec, wstart, pr = spec[keep], wstart[keep], pr[keep]
    F = spec.shape[2] - spec.shape[2] % 2
    spec = spec[:, :, :F].reshape(spec.shape[0], 3, F // 2, 2, spec.shape[3]).mean(3)   # halve the frequency bins
    q = np.clip(np.round(spec * 255), 0, 255).astype(np.uint8)
    # check: these windows reproduce the stage-1 probabilities of the annotate run
    ref = np.array(foc["p"]); tc_ref = np.array(foc["tc"])
    mine = {round(w + 50, 1): pr[i][[CLASSES.index(k) for k in ("eq", "px", "no", "su")]] for i, w in enumerate(wstart)}
    dif = [np.abs(mine[t] - ref[i]).max() for i, t in enumerate(tc_ref) if t in mine]
    print(key, "focus", foc["id"], foc["vote"], "spec", q.shape, "max |dP| vs annotate", round(float(np.max(dif)), 4), "n", len(dif))
    return dict(id=foc["id"], w0=[round(w, 1) for w in wstart], shape=list(q.shape), spec=b64(q))


def hillshade(half_km=26.0, px=520):
    """Grey hillshade around the summit as a base64 JPEG plus its lat/lon bounds."""
    from matplotlib.colors import LightSource
    from PIL import Image
    import io
    z = np.load(DEM); n = 2 ** 10
    xs = (164 + (np.arange(768) + 0.5) / 256) / n * 360 - 180                                  # lon of each column
    ys = 359 + (np.arange(768) + 0.5) / 256
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * ys / n))))                            # lat of each row
    dlat = half_km / 111.2; dlon = half_km / (111.2 * np.cos(np.radians(SUMMIT[0])))
    b = dict(s=SUMMIT[0] - dlat, n=SUMMIT[0] + dlat, w=SUMMIT[1] - dlon, e=SUMMIT[1] + dlon)
    li = np.interp(np.linspace(b["n"], b["s"], px), lat[::-1], np.arange(768)[::-1])
    lj = np.interp(np.linspace(b["w"], b["e"], px), xs, np.arange(768))
    zz = z[np.round(li).astype(int)][:, np.round(lj).astype(int)]
    hs = LightSource(azdeg=315, altdeg=40).hillshade(zz, vert_exag=1.5, dx=half_km * 2000 / px, dy=half_km * 2000 / px)
    buf = io.BytesIO(); Image.fromarray((hs * 255).astype(np.uint8)).save(buf, "JPEG", quality=70)
    return dict(img="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), **b)


if __name__ == "__main__":
    main()
