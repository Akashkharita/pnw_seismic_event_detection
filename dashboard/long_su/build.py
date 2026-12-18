"""Long su Atlas: the sampled su with network envelope duration > 70 s (src/subtype/long_su.py), on the reference gallery's
page (dashboard/ref_gallery/index.html, configured through window.REF.cfg) with its waveform panels and the duration layer.
Groups: W or E of the summit within 9 km, and >= 9 km from the summit.
  ~/miniconda3/envs/surface/bin/python dashboard/long_su/build.py
Out: dashboard/long_su/{index.html, data.js, ev/<id>.json}
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "ref_gallery")
sys.path[:0] = [GAL, os.path.join(HERE, "..", "loud_su")]
import build_data as B                                         # noqa: E402
import build as LB                                             # noqa: E402  (loud_su/build.py: overlay())

L70 = "/data/wsd01/ak287/subtype/infra_scan/long70"
B.SUB = L70                                                    # one() reads <SUB>/infra/<id>.npz
GROUPS = [("rock", "west of summit (< 9 km)"), ("ice", "east of summit (< 9 km)"), ("aval", "far (≥ 9 km)")]


def fix_quality(lc):
    """good: >= 2 arrays, inside the grid, every used azimuth within 30 deg, 90% region <= 10 km2; broad: region > 10 km2;
    failed: on the grid edge or an azimuth residual > 30 deg (two arrays that disagree); none: < 2 usable arrays."""
    if lc is None or not bool(lc.ok):
        return "none"
    edge = not (46.742 < lc.lat < 46.968 and -121.928 < lc.lon < -121.592)
    if edge or max(map(abs, json.loads(lc.baz_res).values()), default=0) > 30:
        return "failed"
    return "broad" if lc.area_km2 > 10 else "good"


def main():
    E = pd.read_csv(f"{L70}/events.csv"); os.makedirs(f"{HERE}/ev", exist_ok=True); evs, stas = [], {}
    Lc = pd.read_csv(f"{L70}/locs.csv").set_index("id"); ALT = json.load(open(f"{L70}/alt_locs.json"))
    for r in E.itertuples():
        d, env = B.one(r._replace(t0=pd.Timestamp(r.t0)))
        json.dump(d, open(f"{HERE}/ev/{r.id}.json", "w"), separators=(",", ":"))
        for s in d["rec"]:
            if s["lat"] is not None:
                stas[s["sta"]] = (s["lat"], s["lon"])
        t = pd.Timestamp(r.t0); x, y = (r.lon - B.SUM[1]) * B.KX, (r.lat - B.SUM[0]) * 111.2; ds = float(np.hypot(x, y))
        g = GROUPS[2][1] if ds >= 9 else GROUPS[0][1] if x < 0 else GROUPS[1][1]
        rise = [s["tp"] - s["tf"] for s in d["rec"][:5] if s["tp"] is not None and s["tf"] is not None and np.isfinite(s["tp"]) and np.isfinite(s["tf"])]
        f = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
        lc = Lc.loc[r.id] if r.id in Lc.index else None; q = fix_quality(lc); ok = q in ("good", "broad")
        evs.append(dict(infra_fix=q if "infra" in d else "no infrasound", n_baz=int(lc.n_baz) if lc is not None else None,
                        d_cat=f(lc.d_cat, 2) if ok else None, area_km2=f(lc.area_km2, 1) if ok else None,
                        d_summit_i=f(lc.d_summit, 2) if ok else None, used=lc.used if ok else None,id=r.id, cls=g, group=g, region=str(t.year), source="catalog v3", lat=round(r.lat, 5), lon=round(r.lon, 5),
                        cat_M=f(r.M), dur=f(r.dur, 1), p_F=f(r.p_F), n_sta=int(r.n_sta), s_db=f(r.snr_db, 1), sector=r.sector,
                        rise=f(np.median(rise), 1) if rise else None, n_infra=len(d.get("infra", [])),
                        note=f"M {r.M:.2f} · network duration {r.dur:.0f} s · {r.sector}" + (
                            f" · infra fix ({q}) {lc.d_cat:.1f} km from catalog" if ok else
                            " · infra fit failed (arrays disagree)" if q == "failed" else " · no infra fix" if "infra" in d else ""),
                        t_utc=t.strftime("%Y-%m-%d %H:%M:%S"), t_local=t.tz_convert(B.TZ).strftime("%Y-%m-%d %H:%M %Z"),
                        x=round(float(x), 2), y=round(float(y), 2), d_summit=round(ds, 2), env=env,
                        d_near=d["rec"][0]["d"] if d["rec"] else None, tf_near=d["rec"][0]["tf"] if d["rec"] else None,
                        has_infra="infra" in d, n_rec=len(d["rec"])))
        if ok and r.id in ALT:
            evs[-1]["alt_loc"] = ALT[r.id]
        print(r.id, len(d["rec"]), "stations", g, flush=True)
    st = [[k, round(float((v[1] - B.SUM[1]) * B.KX), 2), round(float((v[0] - B.SUM[0]) * 111.2), 2)] for k, v in stas.items()]
    years = sorted({e["region"] for e in evs})
    n_inf = sum(e["has_infra"] for e in evs); n_good = sum(e["infra_fix"] == "good" for e in evs)
    n_fix = n_good + sum(e["infra_fix"] == "broad" for e in evs); n_fail = sum(e["infra_fix"] == "failed" for e in evs)
    cfg = dict(
        noPlural=True, altSelectedOnly=True, locToggle=True, scat=["dur", "cat_M"],
        cl={n: k for k, n in GROUPS}, ord=[k for k, _ in GROUPS], cln={k: n for k, n in GROUPS}, regions=years, regionLabel="Year",
        regionNames={y: y for y in years},
        text=dict(h1="Long su Atlas",
                  lede=("Every su in the 33k physics-catalog sample (2010–2025) whose network envelope duration (distance- and "
                        "station-reduced, median over stations) is longer than 70 s: 129 of 33,382 (0.39%). Among the references, "
                        "5 of 15 snow avalanches and none of 14 rockfalls are this long. Each event shows its catalog location, "
                        "waveforms, spectrogram, three-component pickers and, from July 2020, infrasound. Colours: west or east of "
                        "the summit within 9 km, or 9 km and farther. Tick the duration layer to see all sampled su. Infrasound locations "
                        "(pink, 'Infrasound' or 'Both' view): FK back azimuths of every array that passes the coherence test in a "
                        f"window opened to the event length; {n_fix} of the {n_inf} events with infrasound get a fix ({n_good} good, "
                        f"{n_fix - n_good} broad), {n_fail} fits fail because the arrays disagree."),
                  sections=["Compare all events", "All events"],
                  rec="vertical component, 1–20 Hz, stations ordered by distance from the catalog location; time from the catalog event time.",
                  about=("Events: src/subtype/long_su.py (physics_catalog dur_e_bb_r > 70 s). Duration grows with event size (share > 70 s: "
                         "0.18% at M ≤ 0, 18% at M > 1.5), and 55 of the 129 are ≥ 9 km from the summit, so long does not by itself mean "
                         "avalanche. Location and time: catalog v3. Waveforms: PNSN/CC vertical stations; infrasound: first sensor of "
                         "each CC array (2020+).")),
        sorts=[["time", "Date"], ["cls", "Group"], ["dur", "Network duration"], ["cat_M", "Catalog M"], ["d_summit", "Distance from summit"],
               ["p_F", "Flow model p_F"], ["rise", "Rise time"],
               ["n_baz", "Arrays with direction"], ["d_cat", "Infra fix ↔ catalog"], ["area_km2", "Infra 90% region"]],
        sortFmt=dict(dur=[0, " s"], cat_M=[2, ""], p_F=[2, ""], rise=[1, " s"], n_baz=[0, " arr"], d_cat=[1, " km"], area_km2=[1, " km²"]),
        tiles=[["Network duration", "dur", "s", 0], ["Catalog M", "cat_M", "", 2], ["From summit", "d_summit", "km", 1], ["Flow model p_F", "p_F", "", 2],
               ["Rise time (nearest 5)", "rise", "s", 1], ["Stations (features)", "n_sta", "", 0], ["Seismic SNR", "s_db", "dB", 0], ["Infrasound arrays", "n_infra", "", 0],
               ["Arrays with direction", "n_baz", "", 0], ["Infra fix ↔ catalog", "d_cat", "km", 1], ["Infra 90% region", "area_km2", "km²", 1]],
        feats=[["dur", "Network duration (s)", "distance- and station-reduced", False], ["cat_M", "Catalog M", "", False],
               ["d_summit", "Distance from summit (km)", "", False], ["p_F", "Flow model p_F", "physics_catalog avalanche-vs-fall model", False],
               ["rise", "Rise time (s)", "first arrival to peak, median of nearest 5 stations", True], ["s_db", "Seismic SNR (dB)", "", False],
               ["month", "Month", "1 = January", False], ["year", "Year", "", False],
               ["d_cat", "Infra fix ↔ catalog (km)", "", True], ["area_km2", "Infra 90% region (km²)", "", True], ["d_summit_i", "Infra fix from summit (km)", "", False]],
        cols=[["id", "Event"], ["cls_name", "Group"], ["t_utc", "Time (UTC)"], ["cat_M", "M", 2], ["dur", "Duration (s)", 0], ["d_summit", "From summit (km)", 1],
              ["sector", "Sector"], ["p_F", "p_F", 2], ["rise", "Rise (s)", 1], ["n_infra", "Infra arrays", 0],
              ["infra_fix", "Infra fix"], ["used", "Arrays used"], ["d_cat", "Infra ↔ catalog (km)", 1], ["area_km2", "90% region (km²)", 1]])
    data = dict(events=evs, stations=st, half=B.HALF, base=B.basemap(), win=[B.T0, B.T1, B.DT], cfg=cfg, overlay=LB.overlay())
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":"), default=str).replace("NaN", "null") + ";")
    s = open(os.path.join(GAL, "index.html")).read().replace("<title>Rainier Reference Gallery</title>", "<title>Long su Atlas</title>")
    open(f"{HERE}/index.html", "w").write(s)
    print(len(evs), "events", os.path.getsize(f"{HERE}/data.js") // 1024, "KB data.js", "LONG_ATLAS_DONE")


if __name__ == "__main__":
    main()
