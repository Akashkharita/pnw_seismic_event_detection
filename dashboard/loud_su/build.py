"""Heard su Atlas: the su heard on >= 8 infrasound arrays (src/subtype/loud_infra.py), on the reference gallery's page
(dashboard/ref_gallery/index.html, configured through window.REF.cfg) with the same waveform panels.

Location shown: catalog seismic location (marker) and the automatic infrasound fix (pink +, rays, 90% region).
Groups (colour slots): distance of the infrasound fix from the summit; 'not located' when the fit failed.
  ~/miniconda3/envs/surface/bin/python dashboard/loud_su/build.py
Out: dashboard/loud_su/{index.html (copy of the gallery page), data.js, ev/<id>.json}
"""
import os, sys, json, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "ref_gallery"); sys.path.insert(0, GAL)
import build_data as B                                         # noqa: E402

L8 = "/data/wsd01/ak287/subtype/infra_scan/loud8"
B.SUB = L8                                                     # one() reads <SUB>/infra/<id>.npz


def LI_km(la1, lo1, la2, lo2):
    return float(np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85))))
GROUPS = [("rock", "summit (< 1.5 km)"), ("ice", "upper flank (1.5-4 km)"), ("aval", "lower (> 4 km)"), ("rix", "uncertain fix")]


def group(d, lc=None):
    """distance group of the infrasound fix; 'uncertain fix' for < 2 back-azimuth arrays, a 90% region > 10 km2 or a fix
    on the edge of the search grid."""
    if d is None or not np.isfinite(d) or (lc is not None and (lc.n_baz < 2 or lc.area_km2 > 10 or lc.lat <= 46.741 or lc.lat >= 46.968
                                                               or lc.lon <= -121.929 or lc.lon >= -121.592)):
        return GROUPS[3][1]
    return GROUPS[0][1] if d < 1.5 else GROUPS[1][1] if d < 4 else GROUPS[2][1]


def overlay():
    """Duration layer: every su of the physics-catalog sample (33k, cluster_v3 windows, 2010-2025) with its network envelope
    duration (dur_e_bb_r: distance- and station-reduced, median over stations; physics_catalog.py) and catalog location."""
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet").dropna(subset=["lat", "lon", "dur_e_bb_r"])
    return dict(name="Network duration layer", label="network duration", thr=70,
                x=((D.lon - B.SUM[1]) * B.KX).round(2).tolist(), y=((D.lat - B.SUM[0]) * 111.2).round(2).tolist(),
                v=D.dur_e_bb_r.round(1).tolist(), M=D.M.round(2).tolist(), d=D.d_summit_km.round(1).tolist(),
                id=D.id.tolist(), t=pd.to_datetime(D.t, utc=True).dt.strftime("%Y-%m-%d").tolist())


def main():
    E = pd.read_csv(f"{L8}/events.csv"); Lc = pd.read_csv(f"{L8}/locs.csv").set_index("id"); ALT = json.load(open(f"{L8}/alt_locs.json"))
    J = pd.read_csv(f"{L8}/joint/locs.csv").set_index("id"); JA = json.load(open(f"{L8}/joint/alt_locs.json"))   # src/subtype/joint_loc.py
    os.makedirs(f"{HERE}/ev", exist_ok=True); evs, stas = [], {}
    for r in E.itertuples():
        r2 = r._replace(t0=pd.Timestamp(r.t0))
        d, env = B.one(r2)
        json.dump(d, open(f"{HERE}/ev/{r.id}.json", "w"), separators=(",", ":"))
        for s in d["rec"]:
            if s["lat"] is not None:
                stas[s["sta"]] = (s["lat"], s["lon"])
        lc = Lc.loc[r.id] if r.id in Lc.index else None; ok = lc is not None and bool(lc.ok)
        g = group(float(lc.d_summit) if ok else None, lc if ok else None)
        t = pd.Timestamp(r.t0); x, y = (r.lon - B.SUM[1]) * B.KX, (r.lat - B.SUM[0]) * 111.2
        rise = [s["tp"] - s["tf"] for s in d["rec"][:5] if s["tp"] is not None and s["tf"] is not None and np.isfinite(s["tp"]) and np.isfinite(s["tf"])]
        f = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
        rec = dict(id=r.id, cls=g, group=g, region=str(t.year), source="catalog v3", lat=round(r.lat, 5), lon=round(r.lon, 5),
                   elev=f(r.surf_elev_km * 1000, 0), cat_M=f(r.M), n_coh=int(r.n_coh), n_infra=int(r.n_infra), s_db=f(r.s_db, 1),
                   loc_basis=r.loc_basis, coh_stations=r.coh_stations,
                   n_baz=int(lc.n_baz) if lc is not None else None, n_tp=int(lc.n_tp) if lc is not None else None,
                   d_cat=f(lc.d_cat, 2) if ok else None, area_km2=f(lc.area_km2, 1) if ok else None,
                   dt_air=f(lc.t0_air - lc.s_t, 1) if ok else None, elev_i=f(lc.elev, 0) if ok else None,
                   d_summit_i=f(lc.d_summit, 2) if ok else None, rise=f(np.median(rise), 1) if rise else None,
                   note=f"M {r.M:.2f} · heard on {r.n_coh} of {r.n_infra} arrays" + (f" · infra fix {lc.d_cat:.1f} km from catalog" if ok else " · no infra fix"),
                   t_utc=t.strftime("%Y-%m-%d %H:%M:%S"), t_local=t.tz_convert(B.TZ).strftime("%Y-%m-%d %H:%M %Z"),
                   x=round(float(x), 2), y=round(float(y), 2), d_summit=round(float(np.hypot(x, y)), 2), env=env,
                   d_near=d["rec"][0]["d"] if d["rec"] else None, tf_near=d["rec"][0]["tf"] if d["rec"] else None,
                   has_infra="infra" in d, n_rec=len(d["rec"]))
        if r.id in ALT:
            rec["alt_loc"] = ALT[r.id]
        if r.id in JA and r.id in J.index and not bool(J.loc[r.id, "joint_edge"]):
            jl = J.loc[r.id]; rec["alt_loc2"] = JA[r.id]
            rec.update(d_joint_cat=f(LI_km(jl.joint_lat, jl.joint_lon, r.lat, r.lon), 2), joint_area=f(jl.joint_area, 1),
                       d_joint_infra=f(LI_km(jl.joint_lat, jl.joint_lon, lc.lat, lc.lon), 2) if ok else None)
        evs.append(rec); print(r.id, len(d["rec"]), "stations", g, flush=True)
    st = [[k, round(float((v[1] - B.SUM[1]) * B.KX), 2), round(float((v[0] - B.SUM[0]) * 111.2), 2)] for k, v in stas.items()]
    years = sorted({e["region"] for e in evs})
    cfg = dict(
        noPlural=True, altSelectedOnly=True, locToggle=True, scat=["d_summit_i", "dt_air"],
        loc2Label="joint", loc2Button="Joint fix", loc2Name="Joint seismic + infrasound location",
        cl={n: k for k, n in GROUPS}, ord=[k for k, _ in GROUPS], cln={k: n for k, n in GROUPS}, regions=years, regionLabel="Year",
        regionNames={y: y for y in years},
        text=dict(h1="Heard su Atlas",
                  lede=("Every su in the infrasound scan (July 2020 to 2025, within 10 km of the summit, M ≥ 0) whose sound reached at least 8 "
                        "infrasound arrays at the expected time: the loudest acoustic surface events in the catalog. Each shows its catalog "
                        "(seismic) location, an automatic infrasound location (pink: back azimuths from beamforming plus arrival times), "
                        "waveforms, spectrogram, three-component pickers and the infrasound record. Colours group events by how far the "
                        "infrasound location is from the summit (uncertain fix: < 2 back-azimuth arrays, a 90% region > 10 km² or a fix on the search edge). "
                        "The dark × is a joint seismic + infrasound fix (array azimuths, array arrival times and seismic envelope-peak times "
                        "with one shared origin time); 'Joint fix' moves the markers there. Scroll on the map to zoom; Steep slopes and Satellite show the terrain."),
                  sections=["Compare all events", "All events"],
                  rec="vertical component, 1–20 Hz, stations ordered by distance from the catalog location; time from the catalog onset.",
                  about=("Events: src/subtype/loud_infra.py (infra scan su with ≥ 8 arrays whose 1–10 Hz envelope peaks ≥ 6 dB within 10 s of "
                         "the expected acoustic time; chance rate of ≥ 8 such arrays in shifted windows ≈ 0). Infrasound location: automatic "
                         "joint fit of back azimuths (2–10 Hz Bartlett beamforming on each array's sensors, 5° error; arrays with < 4 "
                         "coherent windows or > 15° spread left out; PR03 never used) and envelope peak times (3 s error), 0.34 km/s, "
                         "origin time free; the worst array is dropped while its azimuth misses by > 30°. Catalog location: catalog v3 "
                         "(seismic). Joint fix: src/subtype/joint_loc.py (same azimuths and array times plus 1–20 Hz seismic envelope-peak times at "
                         "stations ≤ 15 km with SNR ≥ 15 dB, 2 s error, speed fitted 1.5–3.5 km/s, one origin time for sound and ground motion). "
                         "Data-split check: azimuth-only, seismic+array-times-only and catalog locations all differ pairwise by ~1.7 km, "
                         "i.e. each is off by ~1.2 km; the joint fix combines the first two. "
                         "Waveforms: PNSN/CC vertical stations; infrasound: first sensor of each CC array.")),
        sorts=[["time", "Date"], ["cls", "Group"], ["cat_M", "Catalog M"], ["n_coh", "Arrays with sound"], ["d_cat", "Infra fix ↔ catalog"],
               ["area_km2", "Infra 90% region"], ["dt_air", "Sound origin − seismic peak"], ["rise", "Rise time"],
               ["d_joint_cat", "Joint fix ↔ catalog"], ["joint_area", "Joint 90% region"]],
        sortFmt=dict(cat_M=[2, ""], n_coh=[0, " arr"], d_cat=[1, " km"], area_km2=[1, " km²"], dt_air=[1, " s"], rise=[1, " s"], d_joint_cat=[1, " km"], joint_area=[1, " km²"]),
        tiles=[["Catalog M", "cat_M", "", 2], ["Arrays with sound", "n_coh", "", 0], ["Back-azimuth arrays used", "n_baz", "", 0],
               ["Infra fix ↔ catalog", "d_cat", "km", 1], ["Infra 90% region", "area_km2", "km²", 1], ["Sound origin − seismic peak", "dt_air", "s", 1],
               ["Infra fix elevation", "elev_i", "m", 0], ["Rise time (nearest 5)", "rise", "s", 1],
               ["Joint fix ↔ catalog", "d_joint_cat", "km", 1], ["Joint fix ↔ infra fix", "d_joint_infra", "km", 1], ["Joint 90% region", "joint_area", "km²", 1]],
        feats=[["cat_M", "Catalog M", "", False], ["n_coh", "Arrays with sound", "", False], ["n_baz", "Back-azimuth arrays used", "", False],
               ["d_cat", "Infra fix ↔ catalog (km)", "distance between infrasound and seismic locations", False],
               ["area_km2", "Infra 90% region (km²)", "", True], ["dt_air", "Sound origin − seismic peak (s)", "", False],
               ["d_summit_i", "Infra fix from summit (km)", "", False], ["elev_i", "Infra fix elevation (m)", "", False],
               ["d_summit", "Catalog location from summit (km)", "", False], ["elev", "Catalog location elevation (m)", "", False],
               ["rise", "Rise time (s)", "first arrival to peak, median of nearest 5 stations", True], ["s_db", "Seismic SNR (dB)", "", False],
               ["month", "Month", "1 = January", False], ["year", "Year", "", False],
               ["d_joint_cat", "Joint fix ↔ catalog (km)", "", False], ["joint_area", "Joint 90% region (km²)", "", True]],
        cols=[["id", "Event"], ["cls_name", "Group"], ["t_utc", "Time (UTC)"], ["cat_M", "M", 2], ["n_coh", "Arrays", 0], ["n_baz", "Baz arrays", 0],
              ["d_cat", "Infra ↔ catalog (km)", 1], ["area_km2", "90% region (km²)", 1], ["dt_air", "Origin − peak (s)", 1],
              ["d_summit_i", "Infra from summit (km)", 1], ["elev_i", "Infra elev (m)", 0], ["rise", "Rise (s)", 1], ["d_joint_cat", "Joint ↔ catalog (km)", 1], ["d_joint_infra", "Joint ↔ infra (km)", 1],
              ["joint_area", "Joint region (km²)", 1], ["coh_stations", "Arrays with sound"]])
    data = dict(events=evs, stations=st, half=B.HALF, base=B.basemap(), win=[B.T0, B.T1, B.DT], cfg=cfg, overlay=overlay())
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":"), default=str).replace("NaN", "null") + ";")
    s = open(os.path.join(GAL, "index.html")).read().replace("<title>Rainier Reference Gallery</title>", "<title>Heard su Atlas</title>")
    open(f"{HERE}/index.html", "w").write(s)
    print(len(evs), "events", os.path.getsize(f"{HERE}/data.js") // 1024, "KB data.js", "ATLAS_DONE")


if __name__ == "__main__":
    main()
