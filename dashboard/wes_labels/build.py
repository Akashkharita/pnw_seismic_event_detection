"""Surface Event Labels for Wes: 100 su (src/subtype/wes_blind.py) under page codes W001..W100, with P(avalanche) and the
group hidden, on the reference gallery's page plus a task card, 6 questions and a label panel (label.html, label.js; labels
in the artifact database, collection 'labels', doc id = page code; answers in 'answers', q1..q6). The key stays in
/data/wsd01/ak287/subtype/infra_scan/wes_blind/key.csv.
  ~/miniconda3/envs/surface/bin/python dashboard/wes_labels/build.py
Out: dashboard/wes_labels/{index.html, data.js, ev/<code>.json}
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "ref_gallery")
sys.path[:0] = [GAL, os.path.join(HERE, "..", "loud_su")]
import build_data as B                                         # noqa: E402
import build as LB                                             # noqa: E402

AB = "/data/wsd01/ak287/subtype/infra_scan/wes_blind"
B.SUB = AB
NAME = "event to label"


def main():
    E = pd.read_csv(f"{AB}/events.csv"); os.makedirs(f"{HERE}/ev", exist_ok=True); evs, stas = [], {}
    f = lambda v, n=2: None if v is None or not np.isfinite(v) else round(float(v), n)
    for r in E.itertuples():
        if not os.path.exists(f"{B.W}/full_net/wave_multi/{r.id}.npz"):
            print(r.code, "no waveforms"); continue
        d, env = B.one(r._replace(t0=pd.Timestamp(r.t0))); d["id"] = r.code
        json.dump(d, open(f"{HERE}/ev/{r.code}.json", "w"), separators=(",", ":"))
        for s in d["rec"]:
            if s["lat"] is not None:
                stas[s["sta"]] = (s["lat"], s["lon"])
        t = pd.Timestamp(r.t0); x, y = (r.lon - B.SUM[1]) * B.KX, (r.lat - B.SUM[0]) * 111.2
        evs.append(dict(id=r.code, cls=NAME, group=NAME, region=str(t.year), source="catalog v3", lat=round(r.lat, 5), lon=round(r.lon, 5),
                        cat_M=f(r.M), n_sta=int(r.n_sta), s_db=f(r.snr_db, 1), n_infra=len(d.get("infra", [])),
                        note=f"M {r.M:.2f} · {np.hypot(x, y):.1f} km from the summit",
                        t_utc=t.strftime("%Y-%m-%d %H:%M:%S"), t_local=t.tz_convert(B.TZ).strftime("%Y-%m-%d %H:%M %Z"),
                        x=round(float(x), 2), y=round(float(y), 2), d_summit=round(float(np.hypot(x, y)), 2), env=env,
                        d_near=d["rec"][0]["d"] if d["rec"] else None, tf_near=d["rec"][0]["tf"] if d["rec"] else None,
                        has_infra="infra" in d, n_rec=len(d["rec"])))
        print(r.code, len(d["rec"]), "stations", len(d.get("infra", [])), "infra", flush=True)
    st = [[k, round(float((v[1] - B.SUM[1]) * B.KX), 2), round(float((v[0] - B.SUM[0]) * 111.2), 2)] for k, v in stas.items()]
    years = sorted({e["region"] for e in evs})
    cfg = dict(
        noPlural=True, scat=["cat_M", "d_summit"],
        cl={NAME: "rix"}, ord=["rix"], cln={"rix": NAME}, regions=years, regionLabel="Year", regionNames={y: y for y in years},
        text=dict(h1="Surface Event Labels",
                  lede=(f"{len(evs)} Mount Rainier surface events from 2020–2025, shown under codes. They mix events our avalanche "
                        "score rates high, middling and low, events heard on many infrasound arrays, and events that last long for "
                        "their size in every season; which is which is hidden until the labels are in. For each event, look at the "
                        "record section, spectrogram, three-component picks, infrasound panel and map, then label it above the panels."),
                  sections=["Compare all events", "All events"],
                  rec="vertical component, 1–20 Hz, stations ordered by distance from the catalog location; time from the catalog event time.",
                  about=("Events: src/subtype/wes_blind.py; key kept off the page. Location and time: catalog v3. Waveforms: PNSN/CC vertical "
                         "stations; infrasound: first sensor of each CC array, 1–10 Hz, scaled to 5× the pre-event noise.")),
        sorts=[["time", "Date"], ["cat_M", "Catalog M"], ["d_summit", "Distance from summit"]],
        sortFmt=dict(cat_M=[2, ""]),
        tiles=[["Catalog M", "cat_M", "", 2], ["From summit", "d_summit", "km", 1], ["Seismic SNR", "s_db", "dB", 0],
               ["Stations", "n_rec", "", 0], ["Infra arrays with data", "n_infra", "", 0]],
        feats=[["cat_M", "Catalog M", "", False], ["d_summit", "Distance from summit (km)", "", False], ["s_db", "Seismic SNR (dB)", "", False]],
        cols=[["id", "Code"], ["t_local", "Local time"], ["cat_M", "M", 2], ["d_summit", "From summit (km)", 1], ["n_infra", "Infra arrays with data", 0]])
    data = dict(events=evs, stations=st, half=B.HALF, base=B.basemap(), win=[B.T0, B.T1, B.DT], cfg=cfg, overlay=LB.overlay())
    open(f"{HERE}/data.js", "w").write("window.REF=" + json.dumps(data, separators=(",", ":"), default=str).replace("NaN", "null") + ";")
    s = open(os.path.join(GAL, "index.html")).read().replace("<title>Rainier Reference Gallery</title>", "<title>Surface Event Labels</title>")
    s = s.replace('<div class="top">', open(f"{HERE}/label.html").read() + '\n      <div class="top">', 1)
    s = s.rstrip() + "\n" + open(f"{HERE}/label.js").read()
    open(f"{HERE}/index.html", "w").write(s)
    print(len(evs), "events", os.path.getsize(f"{HERE}/data.js") // 1024, "KB data.js", "WES_LABELS_DONE")


if __name__ == "__main__":
    main()
