"""The curated summit su traces (summit_su.py curated.csv) in the training format, plus their physical features.

build:  curated.h5 / curated_built.csv in --out, made with build_dataset.work (--velocity path): ground velocity,
        50 Hz, onset -110 .. +170 s, ENZ, scaled by max |x| -- the same as quakexnet_retrain_vel/events.h5.
feats:  curated_feats.csv, the px_diag.py features (Z, onset-20 .. +80 s, velocity 50 Hz) of every built trace, so
        they compare directly with px_diag train_feats.csv / summit_feats.csv.

    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su_build.py build --out /data/wsd01/ak287/summit_su
    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su_build.py feats --out /data/wsd01/ak287/summit_su
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_dataset as bd
import px_diag as pdg


def build(out, procs):
    c = pd.read_csv(os.path.join(out, "curated.csv"))
    c["onset"] = pd.to_datetime(c.onset, utc=True, format="ISO8601").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    c[["station_network_code", "station_code"]] = c.station.str.split(".", expand=True)
    c["station_channel_code"] = "?H"                 # build_dataset asks for cha + "?"
    c["event_id"], c["cls"] = c.id, "su"
    rows = [(i, r.station_network_code, r.station_code, r.station_channel_code, r.onset) for i, r in c.iterrows()]
    X = np.zeros((len(c), 3, bd.NS), np.float16)
    E = np.zeros((len(c), bd.NS // bd.FS), np.float32)
    status = [""] * len(c)
    with Pool(procs, initializer=bd._init, initargs=(True,)) as p:
        for k, (i, res, s) in enumerate(p.imap_unordered(bd.work, rows, chunksize=4)):
            status[i] = s
            if res is not None:
                X[i], E[i] = res
            if k % 1000 == 0:
                print("build", k, "/", len(rows), flush=True)
    c["status"] = status
    print(c.status.value_counts().head(10).to_string(), flush=True)
    ok = (c.status == "ok").to_numpy()
    with h5py.File(os.path.join(out, "curated.h5"), "w") as f:
        f["X"], f["env"] = X[ok], E[ok]
    c[ok].to_csv(os.path.join(out, "curated_built.csv"), index=False)
    c[~ok].to_csv(os.path.join(out, "curated_failed.csv"), index=False)


def feats_chunk(args):
    path, rows = args
    with h5py.File(path) as f:
        Z = f["X"][rows[0]:rows[-1] + 1, 2, pdg.ONSET - pdg.PRE * pdg.FS:pdg.ONSET + pdg.POST * pdg.FS]
    out = []
    for i, z in zip(rows, Z):
        d = pdg.feats(z); d["row"] = i; d["snr_db"] = pdg.snr_db(z); out.append(d)
    return out


def feats(out, procs):
    c = pd.read_csv(os.path.join(out, "curated_built.csv"))
    rows = np.arange(len(c))
    with Pool(procs) as p:
        res = [x for r in p.imap_unordered(feats_chunk, [(os.path.join(out, "curated.h5"), rows[j:j + 200])
                                                         for j in range(0, len(rows), 200)]) for x in r]
    f = pd.DataFrame(res).set_index("row").sort_index()
    f = f.join(c[["id", "group", "station", "onset", "dist", "has_en"]])
    f.to_csv(os.path.join(out, "curated_feats.csv"))
    print("feats", len(f), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "feats"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    build(a.out, a.procs) if a.stage == "build" else feats(a.out, a.procs)


if __name__ == "__main__":
    main()
