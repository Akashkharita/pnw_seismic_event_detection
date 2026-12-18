"""Onsets for the extra ESEC surface events (curated_esec_catalog_for_retraining.csv) with the locked surfcat v4
su picker (v4_eqclass_gaussian/best, P threshold 0.4, E veto 0.5). The old training assumed the onset at 90 s.

Each 3-component trace is picked at 100 Hz (raw, demeaned, ZNE, as in surfcat). The pick closest to 90 s within
30-200 s is kept; traces without one are dropped. The trace is then put on the retraining grid of
build_dataset.py (50 Hz, ENZ, onset at sample 5500, scaled by max |x|), zero-padded where the 270 s clip
ends, with valid_lo / valid_hi marking the real samples.

--velocity --picks esec_all.csv: reuse the picks of an earlier run and rebuild the traces as ground velocity
(response.to_velocity, inventories from IRIS) instead of counts. The picker still sees raw counts, as in surfcat.

Run:  PYTHONPATH=~/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/esec_onsets.py --out DIR
"""
import os, sys, argparse
from glob import glob
import numpy as np, pandas as pd, h5py, torch, obspy
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.expanduser("~/surfcat/src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from response import to_velocity
from surfcat.pick.evaluate import RUNS, clip_stitch, picks
from surfcat.pick.model import SuSpecPicker

ESEC = os.path.expanduser("~/PNW_Seismic_Event_Classification/data/")
SR, THR, VETO = 100, 0.4, 0.5
PRE, POST, FS = 110, 170, 50
NS = (PRE + POST) * FS
SOS_LP = butter(4, 25, "lowpass", fs=SR, output="sos")
SOS_ENV = butter(4, [1, 20], "bandpass", fs=FS, output="sos")


def load(event_id, station, velocity=False):
    files = glob(f"{ESEC}iris_esec_waveforms/waveforms/{event_id}/*.{station}.*")
    if len(files) != 3:
        return None, None
    st = obspy.Stream()
    for f in files:
        st += obspy.read(f)
    st.merge(method=1, fill_value=0)
    if velocity:
        n0 = len(st)
        to_velocity(st)
        if len(st) < n0:
            return None, None
    for tr in st:
        tr.detrend("demean")
        if tr.stats.sampling_rate != SR:
            tr.resample(SR)
    t0 = max(tr.stats.starttime for tr in st)
    st.trim(t0, min(tr.stats.endtime for tr in st))
    n = min(len(tr.data) for tr in st)
    x = np.zeros((3, n))                                           # ZNE for the picker
    for tr in st:
        k = {"Z": 0, "N": 1, "1": 1, "E": 2, "2": 2}.get(tr.stats.channel[-1])
        if k is None:
            return None, None
        x[k] = tr.data[:n]
    return x, t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--velocity", action="store_true")
    ap.add_argument("--picks", default=None, help="esec_all.csv of an earlier run: reuse its picks")
    a = ap.parse_args()
    old = pd.read_csv(a.picks).set_index(["event_id", "station"]) if a.picks else None
    model = None if old is not None else SuSpecPicker.load(os.path.join(RUNS, "v4_eqclass_gaussian", "best")).to("cuda").eval()
    d = pd.read_csv(ESEC + "curated_esec_catalog_for_retraining.csv", index_col=0)
    rows, X, E = [], [], []
    for r in d.itertuples():
        x, t0 = load(r.event_id, r.station, a.velocity)
        if x is None or x.shape[1] < 12000:
            continue
        if old is not None:
            key = (f"esec{r.event_id}", r.station)
            if key not in old.index or old.loc[key, "status"] != "ok":
                continue
            k, peak = int(round(old.loc[key, "pick_s"] * SR)), float(old.loc[key, "pick_peak"])
        else:
            with torch.no_grad():
                pe = clip_stitch(model, x, "cuda", classes=(0, 2))
            p = np.where(maximum_filter1d(pe[1], size=6 * SR + 1) >= VETO, 0.0, pe[0])
            at = picks(p, THR, 5 * SR)
            at = at[(at >= 30 * SR) & (at <= 200 * SR)]
            if not len(at):
                rows.append(dict(event_id=r.event_id, station=r.station, status="no_pick"))
                continue
            k = at[np.argmin(np.abs(at - 90 * SR))]; peak = float(p[k])
        y = sosfiltfilt(SOS_LP, x, axis=-1)[:, ::2][[2, 1, 0]]         # 50 Hz, ENZ
        o = k // 2
        g = np.zeros((3, NS), np.float32)
        lo = max(0, PRE * FS - o); hi = min(NS, PRE * FS - o + y.shape[1])
        g[:, lo:hi] = y[:, lo - (PRE * FS - o):hi - (PRE * FS - o)]
        g /= np.abs(g).max() + 1e-20
        z = sosfiltfilt(SOS_ENV, g[2].astype(np.float64)) ** 2
        X.append(g.astype(np.float16)); E.append(z.reshape(-1, FS).mean(1).astype(np.float32))
        rows.append(dict(event_id=f"esec{r.event_id}", station=r.station, status="ok", cls="su",
                         pick_s=k / SR, pick_peak=peak, onset=str(t0 + k / SR),
                         valid_lo=lo, valid_hi=hi, esec_type=r.type))
    t = pd.DataFrame(rows)
    print(t.status.value_counts().to_dict(), "pick_s:", t.pick_s.describe().round(1).to_dict())
    os.makedirs(a.out, exist_ok=True)
    with h5py.File(os.path.join(a.out, "esec.h5"), "w") as f:
        f["X"] = np.stack(X); f["env"] = np.stack(E)
    t[t.status == "ok"].to_csv(os.path.join(a.out, "esec.csv"), index=False)
    t.to_csv(os.path.join(a.out, "esec_all.csv"), index=False)


if __name__ == "__main__":
    main()
