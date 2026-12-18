"""Numbers for the "Test datasets" box of the progress report (dashboard/association): what each QuakeXNet test
(v4-v13) contains and what it showed.

  split    the held-out PNWML test split (onset year 2021-22; train.py split_of): class counts per year for all
           splits, test traces/events per class, at Rainier stations or elsewhere
  shift    evaluate.py on v4: share of true px called su by onset position, v3 vs v4 (models/quakexnet_v4/eval.log)
  snr      eval_snr.py: su->px, su->su, px->su, px->px by burial SNR, each model from its own run (v3 from the v13 run)
  gate     summit gate: px and su detections per station-day for v3 (data/detection_gpu) and v5-v13 (gate_v*)

Run with the surface env from the repo root:
    python src/retrain/export_testsets.py      -> dashboard/association/data/testsets.json
"""
import os, sys, json, glob
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import RAINIER

DATA = "/data/wsd01/ak287/quakexnet_retrain_vel"
OUT = "dashboard/association/data/testsets.json"
GATE_MODELS = ["v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13"]

ev = pd.read_csv(f"{DATA}/events.csv")
ev["year"] = pd.to_datetime(ev.onset, utc=True, format="mixed").dt.year
ev["rainier"] = ev.station_code.isin(RAINIER)
te = ev[ev.year >= 2021]
nz = pd.read_csv(f"{DATA}/noise.csv")
split = dict(
    per_year=ev.groupby(["year", "cls"]).size().unstack(fill_value=0).reset_index().to_dict("records"),
    test=[dict(cls=c, traces=int((te.cls == c).sum()), events=int(te[te.cls == c].event_id.nunique()),
               rainier_traces=int(((te.cls == c) & te.rainier).sum()),
               rainier_events=int(te[(te.cls == c) & te.rainier].event_id.nunique())) for c in ["eq", "px", "su"]],
    stations=int(te.station_code.nunique()), noise_test=int((nz.trace_start_time.str[:4].astype(int) >= 2021).sum()),
)

# evaluate.py prints one JSON line per model: "v3 {...}" and "new {...}"
shift = {}
for line in open("models/quakexnet_v4/eval.log"):
    k, _, rest = line.partition(" ")
    if k in ("v3", "new") and rest.startswith("{"):
        r = json.loads(rest)
        shift["v4" if k == "new" else k] = dict(by_pos=r["px_called_su_by_pos"], macro_f1=r["all"]["macro_f1"],
                                                f1_trained=r["training_range"]["macro_f1"], f1_outside=r["outside"]["macro_f1"])

SNR_FILES = {"v4": "v4/eval_snr", "v5": "v5/eval_snr", "v6": "v6/eval_snr", "v7": "v7/eval_snr", "v8": "v9/eval_snr_pnwml",
             "v9": "v9/eval_snr_pnwml", "v10": "v10/eval_snr_pnwml", "v11": "v10/eval_snr_pnwml",
             "v12": "v12/eval_snr_pnwml", "v13": "v13/eval_snr_pnwml", "v3": "v13/eval_snr_pnwml"}
snr = []
for m, f in SNR_FILES.items():
    d = pd.read_csv(f"models/quakexnet_{f}/eval_snr.csv")
    d = d[d.model == m]
    if "stations" in d: d = d[d.stations == "all"]
    snr += [dict(model=m, snr=str(r.snr), su_px=float(r["su->px"]), su_su=float(r["su->su"]), px_su=float(r["px->su"]),
                 px_px=float(r["px->px"]), f1=float(r.macro_f1)) for _, r in d.iterrows()]


def gate_counts(root):
    rows = []
    for f in glob.glob(os.path.join(root, "*", "*_events.csv")):
        b = os.path.basename(f)
        c = pd.read_csv(f, usecols=["class"])["class"].value_counts()
        rows.append(dict(sta=b.split("_")[0].split(".")[1], day=b.split("_")[1], px=int(c.get("px", 0)),
                         su=int(c.get("su", 0)), eq=int(c.get("eq", 0))))
    return rows


gate = {m: gate_counts(f"/data/wsd01/ak287/gate_{m}") for m in GATE_MODELS}
days = {(r["sta"], r["day"]) for r in gate["v13"]}
v3 = []
for s, d in sorted(days):
    f = glob.glob(f"data/detection_gpu/{d[:4]}/*.{s}_{d}_*_events.csv")
    c = pd.read_csv(f[0], usecols=["class"])["class"].value_counts()
    v3.append(dict(sta=s, day=d, px=int(c.get("px", 0)), su=int(c.get("su", 0)), eq=int(c.get("eq", 0))))
gate["v3"] = v3

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(split=split, shift=shift, snr=snr, gate=gate), open(OUT, "w"), separators=(",", ":"))
print(OUT, os.path.getsize(OUT), "bytes")
print(pd.DataFrame(split["test"]).to_string(), "\nstations", split["stations"], "noise", split["noise_test"])
g = pd.DataFrame([dict(r, model=m) for m, rs in gate.items() for r in rs]).groupby("model")[["px", "su"]].sum()
print((g.px / (g.px + g.su)).round(3).to_dict(), len(days), "station-days")
