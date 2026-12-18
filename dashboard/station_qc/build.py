"""Data for the Rainier Station QC page (index.html = template.html + data). Refreshes the parts that follow the QC
run (src/retrain/station_qc.py): the spans, the per-station counts, the per-station daily series of step 2 (now with
the gain_low / gain_high / excess days of the 10 Nov 2026 rules), and the share of events touched. The worked
examples of steps 1, 3 and 4 (pair, scatter, examples) are kept from the existing data.json.

  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python dashboard/station_qc/build.py
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "src", "retrain"))
import station_qc as Q

PRE_8NOV = "/data/wsd01/ak287/relabel/station_qc/bad_spans_pre2023.csv"
PRE_10NOV = "/data/wsd01/ak287/relabel/station_qc/bad_spans_pre_gain_2026-11-10.csv"
FEAT = ["UW.RCS", "UW.STAR", "CC.RUSH", "UW.RVC", "UW.RER", "UW.LON", "UW.LO2", "UW.FMW"]
CODE = {"ok": 0, "dead": 1, "noisy": 2, "broken": 3, "gain_low": 4, "gain_high": 5, "excess": 6}


def main():
    D = json.load(open(os.path.join(HERE, "data.json")))
    sp = pd.read_csv(Q.SPANS)
    key = lambda d: set(zip(d.station, d.kind, d.start, d.end))
    k8 = key(pd.read_csv(PRE_8NOV)) if os.path.exists(PRE_8NOV) else set()
    k10 = key(pd.read_csv(PRE_10NOV))
    sp["new"] = [0 if k in k8 else (1 if k in k10 else 2) for k in zip(sp.station, sp.kind, sp.start, sp.end)]
    D["spans"] = json.loads(sp.to_json(orient="records"))

    sd = pd.read_csv(os.path.join(Q.OUT, "station_day.csv"), parse_dates=["t"])
    new, pairs = Q.new_rules(sd)
    nk = new.drop_duplicates(["station", "t"]).set_index(["station", "t"]).kind
    sd["kind2"] = sd.kind
    idx = pd.MultiIndex.from_arrays([sd.station, sd.t])
    m = idx.isin(nk.index)
    sd.loc[m & (sd.kind == "ok"), "kind2"] = nk.reindex(idx[m & (sd.kind == "ok")]).to_numpy()
    feat = {}
    for s in FEAT:
        x = sd[sd.station == s].sort_values("t")
        if len(x):
            feat[s] = dict(day=x.day.tolist(), dev=x.dev.round(3).tolist(), snr=x.snr.round(1).tolist(), n=x.n.astype(int).tolist(),
                           kind=x.kind2.map(CODE).astype(int).tolist(), snr0=round(float(x.snr0.iloc[0]), 1))
    D["feat"] = feat
    st = D["stats"]
    for r in st["stations"]:
        x = sd[sd.station == r["s"]]
        r.update(days=int(len(x)), bad=int((x.kind2 != "ok").sum()), spans=int((sp.station == r["s"]).sum()))
    st["kinds"] = {k: int(v) for k, v in sd.kind2.value_counts().items()}
    st["n_rows"] = int(len(sd))
    bad = pd.Series(False, index=sd.index)
    for r in sp.itertuples():
        bad |= (sd.station == r.station) & (sd.t >= r.start) & (sd.t < r.end)
    D["touched"] = int(sd[bad].groupby("day").n.max().sum())
    D["n_ev"] = int(sd.groupby("day").n.max().sum())
    D["twins"] = pairs
    D["rules"] = dict(gain=Q.GAIN, excess=round(float(10 ** Q.EXCESS), 2), twin_km=Q.TWIN_KM, min_days=Q.MIN_DAYS_NEW)
    js = json.dumps(D, separators=(",", ":"))
    open(os.path.join(HERE, "data.json"), "w").write(js)
    open(os.path.join(HERE, "index.html"), "w").write(open(os.path.join(HERE, "template.html")).read().replace("__DATA__", js))
    print(len(sp), "spans;", sp.new.value_counts().to_dict(), "; kinds", st["kinds"], "; touched", D["touched"], "of", D["n_ev"])


if __name__ == "__main__":
    main()
