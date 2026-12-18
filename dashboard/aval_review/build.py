"""Avalanche Review: catalog su with a high storm-avalanche probability (C145, P > 0.5) next to M-matched low-P controls, on
the reference gallery's page (dashboard/ref_gallery/index.html, configured through window.REF.cfg) with its waveform panels.
Events: src/subtype/aval_review.py (2020+, random high-P picks, controls from the same snow stratum).
  ~/miniconda3/envs/surface/bin/python dashboard/aval_review/build.py
Out: dashboard/aval_review/{index.html, data.js, ev/<id>.json}
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "ref_gallery")
sys.path[:0] = [GAL, os.path.join(HERE, "..", "loud_su")]
import build_data as B                                         # noqa: E402
import build as LB                                             # noqa: E402  (loud_su/build.py: overlay())

AR = "/data/wsd01/ak287/subtype/infra_scan/aval_review"
B.SUB = AR                                                     # one() reads <SUB>/infra/<id>.npz
GROUPS = [("aval", "high P(avalanche) > 0.5"), ("rock", "control: P < 0.05, same snow")]   # page codes (colours, markers)
GNAME = {"high": GROUPS[0][1], "low": GROUPS[1][1]}


def main():
    E = pd.read_csv(f"{AR}/events.csv"); os.makedirs(f"{HERE}/ev", exist_ok=True); evs, stas = [], {}
    f = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
    for r in E.itertuples():
        if not os.path.exists(f"{B.W}/full_net/wave_multi/{r.id}.npz"):
            print(r.id, "no waveforms"); continue
        d, env = B.one(r._replace(t0=pd.Timestamp(r.t0)))
        json.dump(d, open(f"{HERE}/ev/{r.id}.json", "w"), separators=(",", ":"))
        for s in d["rec"]:
            if s["lat"] is not None:
                stas[s["sta"]] = (s["lat"], s["lon"])
        t = pd.Timestamp(r.t0); x, y = (r.lon - B.SUM[1]) * B.KX, (r.lat - B.SUM[0]) * 111.2
        rise = [s["tp"] - s["tf"] for s in d["rec"][:5] if s["tp"] is not None and s["tf"] is not None and np.isfinite(s["tp"]) and np.isfinite(s["tf"])]
        heard = "heard" if r.fire == 1 else "not heard" if r.fire == 0 else "no infra test"
        evs.append(dict(id=r.id, cls=GNAME[r.grp], group=GNAME[r.grp], region=str(t.year), source="catalog v3", lat=round(r.lat, 5), lon=round(r.lon, 5),
                        cat_M=f(r.M), dur=f(r.dur, 1), ex=f(r.ex), p_aval=f(r.p_aval), snow72=f(r.snow72, 1), surf_km=f(r.surf_elev_km, 2), elev=f(r.surf_elev_km * 1000, 0),
                        p_F=f(r.p_F), n_sta=int(r.n_sta), s_db=f(r.snr_db, 1), sector=r.sector, stratum=r.g, heard=heard,
                        rise=f(np.median(rise), 1) if rise else None, n_infra=len(d.get("infra", [])),
                        note=(f"P(avalanche) {r.p_aval:.2f} · M {r.M:.2f} · duration {r.dur:.0f} s ({10 ** r.ex:.1f}× expected for its size) · "
                              f"snow 72 h {r.snow72:.0f} cm · surface {r.surf_elev_km:.1f} km · infrasound: {heard}"),
                        t_utc=t.strftime("%Y-%m-%d %H:%M:%S"), t_local=t.tz_convert(B.TZ).strftime("%Y-%m-%d %H:%M %Z"),
                        x=round(float(x), 2), y=round(float(y), 2), d_summit=round(float(np.hypot(x, y)), 2), env=env,
                        d_near=d["rec"][0]["d"] if d["rec"] else None, tf_near=d["rec"][0]["tf"] if d["rec"] else None,
                        has_infra="infra" in d, n_rec=len(d["rec"])))
        print(r.id, len(d["rec"]), "stations", r.grp, flush=True)
    st = [[k, round(float((v[1] - B.SUM[1]) * B.KX), 2), round(float((v[0] - B.SUM[0]) * 111.2), 2)] for k, v in stas.items()]
    years = sorted({e["region"] for e in evs}); nh = sum(e["group"] == GNAME["high"] for e in evs); nl = len(evs) - nh
    cfg = dict(
        noPlural=True, scat=["ex", "cat_M"],
        cl={n: k for k, n in GROUPS}, ord=[k for k, _ in GROUPS], cln={k: n for k, n in GROUPS}, regions=years, regionLabel="Year",
        regionNames={y: y for y in years},
        text=dict(h1="Avalanche Review",
                  lede=(f"Do the catalog su that the storm-avalanche score calls likely avalanches look like avalanches? {nh} su picked at "
                        "random among the 136 sample su from 2020–2025 with P(avalanche) > 0.5, next to "
                        f"{nl} controls from the same snow condition with about the same magnitude but P < 0.05. P comes from "
                        "how much longer an event lasts than its size, distance and SNR predict, after fresh snow (ERA5), "
                        "compared with the same winter without new snow. Known Rainier avalanches score P 0.5–0.8 on this scale; "
                        "winter rockfalls about 0.3. Look for: a slow emergent build-up, a long body, no sharp P/S, and "
                        "infrasound that is weak or late for a snow avalanche."),
                  sections=["Compare all events", "All events"],
                  rec="vertical component, 1–20 Hz, stations ordered by distance from the catalog location; time from the catalog event time.",
                  about=("Events: src/subtype/aval_review.py from src/subtype/aval_score.py (claim C145). The score is a population "
                         "estimate: about 10% of su after fresh snow are extra (avalanche) events, so a P of 0.6 still means a 40% "
                         "chance the event is something else. Location and time: catalog v3. Waveforms: PNSN/CC vertical stations; "
                         "infrasound: first sensor of each CC array.")),
        sorts=[["p_aval", "P(avalanche)"], ["time", "Date"], ["cls", "Group"], ["ex", "Excess duration"], ["dur", "Network duration"],
               ["cat_M", "Catalog M"], ["snow72", "Snow 72 h"], ["surf_km", "Surface elevation"], ["d_summit", "Distance from summit"], ["rise", "Rise time"]],
        sortFmt=dict(p_aval=[2, ""], ex=[2, ""], dur=[0, " s"], cat_M=[2, ""], snow72=[0, " cm"], surf_km=[1, " km"], rise=[1, " s"]),
        tiles=[["P(avalanche)", "p_aval", "", 2], ["Excess duration (log10)", "ex", "", 2], ["Network duration", "dur", "s", 0],
               ["Catalog M", "cat_M", "", 2], ["Snow in 72 h", "snow72", "cm", 0], ["Surface elevation", "surf_km", "km", 1],
               ["From summit", "d_summit", "km", 1], ["Rise time (nearest 5)", "rise", "s", 1], ["Seismic SNR", "s_db", "dB", 0],
               ["Infrasound arrays", "n_infra", "", 0]],
        feats=[["p_aval", "P(avalanche)", "C145 storm-avalanche score", False], ["ex", "Excess duration (log10)", "vs size, distance, SNR", False],
               ["dur", "Network duration (s)", "", False], ["cat_M", "Catalog M", "", False], ["snow72", "Snow in 72 h (cm)", "ERA5", False],
               ["surf_km", "Surface elevation (km)", "", False], ["d_summit", "Distance from summit (km)", "", False],
               ["rise", "Rise time (s)", "first arrival to peak, median of nearest 5", True], ["s_db", "Seismic SNR (dB)", "", False]],
        cols=[["id", "Event"], ["cls_name", "Group"], ["t_utc", "Time (UTC)"], ["p_aval", "P(aval)", 2], ["ex", "Excess", 2], ["cat_M", "M", 2],
              ["dur", "Duration (s)", 0], ["snow72", "Snow 72 h (cm)", 0], ["surf_km", "Elev (km)", 1], ["d_summit", "From summit (km)", 1],
              ["sector", "Sector"], ["heard", "Infrasound"], ["rise", "Rise (s)", 1]])
    data = dict(events=evs, stations=st, half=B.HALF, base=B.basemap(), win=[B.T0, B.T1, B.DT], cfg=cfg, overlay=LB.overlay())
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":"), default=str).replace("NaN", "null") + ";")
    s = open(os.path.join(GAL, "index.html")).read().replace("<title>Rainier Reference Gallery</title>", "<title>Avalanche Review</title>")
    open(f"{HERE}/index.html", "w").write(s)
    print(len(evs), "events", os.path.getsize(f"{HERE}/data.js") // 1024, "KB data.js", "AVAL_REVIEW_DONE")


if __name__ == "__main__":
    main()
