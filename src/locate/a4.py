"""The surface-event picker a4 (surfcat SuSpecPicker, seeds 0-2) as surfcat's ESEC location test runs it
(scripts/esec_locate.py pick), batched over many traces on the GPU.

Per trace: surfcat.pick.evaluate.clip_stitch with classes (P, E) for each seed, mean over seeds; P is vetoed (set to
0) within 3 s of any E >= 0.5 (earthquake P, the picker's reject class); candidate picks are the peaks of P above the
mean of the seeds' thresholds, at least 5 s apart. The batched stitching is clip_stitch's, done for all traces of one
length at once; check_against_clip_stitch() verifies they agree.

Env: seisbench-310 with PYTHONPATH=/home/ak287/surfcat/src.
"""
import os
import numpy as np

SURFCAT = "/home/ak287/surfcat"
SR = 100
WIN, STRIDE, EDGE = 12000, 2000, 1000            # surfcat.pick.evaluate defaults
VETO_S, MIN_SEP_S = 6, 5


class A4:
    def __init__(self, dev="cuda"):
        import torch, pandas as pd
        from surfcat.pick.model import SuSpecPicker
        from surfcat.pick.evaluate import RUNS
        self.torch, self.dev = torch, dev
        self.ms = [SuSpecPicker.load(os.path.join(RUNS, f"a4_s{s}", "best")).to(dev).eval() for s in range(3)]
        summ = pd.read_csv(os.path.join(SURFCAT, "data/qc/xvolc/summary.csv")).set_index("run")
        self.thr = float(summ.loc[[f"a4_s{s}" for s in range(3)], "thr"].mean())

    def probs(self, X, chunk=48):
        """X (T, 3, n) ZNE counts at 100 Hz -> (T, 2, n) seed-mean stitched (P, E) probabilities, float32."""
        from surfcat.pick.evaluate import window_starts
        torch = self.torch
        T, _, n = X.shape
        starts = window_starts(n, WIN, STRIDE, 0)
        out = np.zeros((T, 2, n), np.float32)
        with torch.no_grad():
            for c0 in range(0, T, chunk):
                x = torch.from_numpy(np.ascontiguousarray(X[c0:c0 + chunk])).to(self.dev, torch.float64)
                w = torch.stack([x[:, :, s:s + WIN] for s in starts], 1)                   # (t, nw, 3, WIN)
                w = w - w.mean(-1, keepdim=True)
                w = w / (w.std(-1, keepdim=True, unbiased=False) + 1e-10)
                wt = w.reshape(-1, 3, WIN).float()
                acc = torch.zeros((len(x), 2, n), dtype=torch.float64, device=self.dev)
                for m in self.ms:
                    p = torch.cat([torch.softmax(m(wt[i:i + 64], logits=True), 1)[:, [0, 2]] for i in range(0, len(wt), 64)])
                    p = p.double().reshape(len(x), len(starts), 2, WIN)
                    o = torch.zeros_like(acc)
                    for j, s in enumerate(starts):
                        lo = 0 if s == 0 else EDGE
                        hi = WIN if s + WIN >= n else WIN - EDGE
                        o[:, :, s + lo:s + hi] = torch.maximum(o[:, :, s + lo:s + hi], p[:, j, :, lo:hi])
                    acc += o
                out[c0:c0 + chunk] = (acc / len(self.ms)).float().cpu().numpy()
        return out

    def candidates(self, pe, lo, hi):
        """Candidate picks of one trace's (2, n) probabilities within samples [lo, hi): (sample indices, P values)."""
        from scipy.ndimage import maximum_filter1d
        from scipy.signal import find_peaks
        pr = np.where(maximum_filter1d(pe[1], size=VETO_S * SR + 1) >= 0.5, 0.0, pe[0])
        at, _ = find_peaks(pr, height=self.thr, distance=MIN_SEP_S * SR)
        at = at[(at >= lo) & (at < hi)]
        return at, pr[at]


def check_against_clip_stitch(n_events=3):
    """Batched probabilities vs surfcat's clip_stitch on a few ESEC events (max abs difference)."""
    import glob, sys
    from obspy import read, UTCDateTime
    import pandas as pd
    sys.path.insert(0, os.path.join(SURFCAT, "scripts"))
    import esec_locate as L
    from surfcat.pick.evaluate import clip_stitch
    a = A4()
    ev = pd.read_csv(os.path.join(SURFCAT, "data/esec_loc/events.csv"), parse_dates=["start"])
    worst = 0.0
    for r in ev.head(n_events).itertuples():
        p = os.path.join(SURFCAT, "data/esec_loc/waveforms", str(r.eventid), "event.mseed")
        if not os.path.exists(p):
            continue
        X = L.to_arrays(read(p), UTCDateTime(r.start.to_pydatetime()) - 180, 600 * SR)
        keys = list(X)[:4]
        pb = a.probs(np.stack([X[k] for k in keys]))
        for i, k in enumerate(keys):
            ref = np.mean([clip_stitch(m, X[k], "cuda", classes=(0, 2)) for m in a.ms], axis=0)
            worst = max(worst, float(np.abs(ref - pb[i]).max()))
    print("max |batched - clip_stitch| =", worst)
    return worst


if __name__ == "__main__":
    check_against_clip_stitch()
