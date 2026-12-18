"""Flag noise windows (PNWML noise.h5 and Rainier rainier_noise.h5) that are not clean noise; see noise_diag.py.

Three independent checks per 150 s window, all on Z unless stated:
  drift   long-period drift swamped the signal before float16 storage: max|raw| / std(1-20 Hz) > DRIFT_R
  physics 1-20 Hz envelope (1 s mean square, detrended + tapered, 5 s edges dropped): peak/median in dB and
          max STA/LTA (1 s / 20 s)
  picker  surfcat su picker v4 (a4, 3-seed mean, as scripts/cont_pick.py): max P and max E (eq onset) prob
          over all 3 components; windows upsampled 50 -> 100 Hz, ENZ -> ZNE
QuakeXNet is not used, so the cleaning does not depend on the model being retrained.

Out (--out): flags.csv, one row per window (set, row in its h5, station, time, the metrics).

PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/noise_clean.py \
    --data /data/wsd01/ak287/quakexnet_retrain_vel --out /data/wsd01/ak287/noise_clean
"""
import os, argparse
import numpy as np, pandas as pd, h5py, torch
import scipy.signal as ss

FS, NW = 50, 150 * 50
DRIFT_R = 300
SURFCAT = "/home/ak287/surfcat"


def physics(X):
    """(peak/median dB, max STA/LTA, max|raw| / std 1-20 Hz) per window, from Z."""
    b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
    raw = X[:, 2].astype(np.float64)
    z = ss.detrend(raw, axis=-1) * ss.windows.tukey(raw.shape[-1], 0.1)
    z = ss.filtfilt(b, a, z, axis=-1)[:, 5 * FS:-5 * FS]                     # drop taper/filter edges
    e = (z ** 2).reshape(len(z), -1, FS).mean(-1)                           # 1 s mean square, 140 s
    pm = 10 * np.log10(e.max(1) / (np.median(e, 1) + 1e-30) + 1e-30)
    lta = np.stack([np.convolve(r, np.ones(20) / 20, "valid") for r in e])[:, :-1]
    sl = (e[:, 20:] / (lta + 1e-30)).max(1)
    sd = z.std(1)
    r = np.abs(raw).max(1) / (sd + 1e-30)
    return pm, sl, np.where(sd > 0, r, np.inf)


def load_a4(dev):
    from surfcat.pick.model import SuSpecPicker
    from surfcat.pick.evaluate import RUNS
    return [SuSpecPicker.load(os.path.join(RUNS, f"a4_s{s}", "best")).to(dev).eval() for s in range(3)]


@torch.no_grad()
def picker(models, X, dev, bs=256):
    """Max P and E prob per window (3-seed mean, max over time), 120 s windows at 0, 15 and 30 s."""
    from surfcat.pick.evaluate import clip_stitch
    x = ss.resample_poly(X[:, [2, 1, 0]].astype(np.float64), 2, 1, axis=-1)  # ZNE, 100 Hz
    out = np.zeros((len(x), 2))
    for i in range(len(x)):
        pe = np.mean([clip_stitch(m, x[i], dev, classes=(0, 2), stride=1500) for m in models], axis=0)
        out[i] = pe[:, 10 * 100:-10 * 100].max(1)                           # ignore 10 s clip edges
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    models = load_a4(dev)
    rows = []
    for tag, h5, csv in [("rainier", "rainier_noise.h5", "rainier_noise.csv"), ("pnwml", "noise.h5", "noise.csv")]:
        m = pd.read_csv(os.path.join(a.data, csv))
        with h5py.File(os.path.join(a.data, h5)) as f:
            for i in range(0, len(m), a.chunk):
                X = f["X"][i:i + a.chunk]
                pm, sl, r = physics(X)
                pk = picker(models, X, dev)
                d = m.iloc[i:i + a.chunk][["station_network_code", "station_code", "station_channel_code",
                                           "trace_start_time"]].copy()
                d.insert(0, "row", np.arange(i, i + len(X))); d.insert(0, "set", tag)
                d["has_en"] = (np.abs(X[:, :2]).max(-1) > 0).all(1)
                d["peak_med_db"], d["stalta_max"], d["drift_r"] = pm.round(2), sl.round(2), r.round(1)
                d["a4_p"], d["a4_e"] = pk[:, 0].round(3), pk[:, 1].round(3)
                rows.append(d)
                print(tag, i + len(X), "/", len(m), flush=True)
    df = pd.concat(rows, ignore_index=True)
    df["drift"] = df.drift_r > DRIFT_R
    df.to_csv(os.path.join(a.out, "flags.csv"), index=False)
    print(df.groupby("set")[["drift"]].mean())


if __name__ == "__main__":
    main()
