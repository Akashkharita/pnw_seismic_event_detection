"""su/px confusion vs SNR on the held-out test split: each test event window is buried in PNWML noise
(train.Sampler.bury) at a fixed SNR, plus the clean windows. v4 passed evaluate.py yet called weak summit su px;
this is the check that catches it.

Run with the surface env:  python src/retrain/eval_snr.py --data ... --models v4=models/quakexnet_v4/best.pt v5=... --out ...
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from train import load, Prep, Sampler, fixed_set, buried_set, predict_w, CLS, sta_heldout
from load_model import load_quakexnet
from sklearn.metrics import f1_score

SNRS = [5, 8, 12, 16, 20, 30]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path; v3 is always included")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rnoise_share", type=float, default=0.0, help="bury test events in Rainier noise (1 = only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    ev, X, env, nz, N = load(a.data)
    s = Sampler(ev, X, env, nz, N, "test", dev, 0, rnoise_share=a.rnoise_share)
    print("burial noise: rainier share", s.rshare, "of", len(s.ridx), "rainier /", len(s.nidx), "pnwml test traces", flush=True)
    rows, starts, y, pos, _ = fixed_set(s, [-10, 0, 10, 25, 40, 60], 0)
    tcls = ev.cls.to_numpy()[rows]
    ho = np.array([sta_heldout(x) for x in ev.sta.to_numpy()[rows]])   # stations v7 never trained on
    models = {"v3": load_quakexnet(device=dev)}
    for nm in a.models:
        k, p = nm.split("=")
        m = load_quakexnet(device=dev); m.load_state_dict(torch.load(p, map_location=dev)); models[k] = m.eval()
    out = []
    sets = [("clean", None)] + [(f"{d}dB", d) for d in SNRS]
    for tag, d in sets:
        if d is None:
            W = torch.stack([s.X[r, :, t:t + 5000] for r, t in zip(rows, starts)]); yy = y; own = None
        else:
            W, yy, own = buried_set(s, rows, starts, y, snr_db=d, seed=1)
            keep = own >= d                                     # only events that were at least this loud
            W, yy = W[torch.tensor(keep, device=dev)], yy[keep]
        tc, th = (tcls, ho) if d is None else (tcls[keep], ho[keep])
        for k, m in models.items():
            pall = predict_w(m, Prep(m, dev), W).argmax(1)
            for sub, sm in [("all", np.ones(len(yy), bool)), ("heldout_sta", th)]:
                pred, ys, ts = pall[sm], yy[sm], tc[sm]
                r = dict(snr=tag, model=k, stations=sub, n=len(ys), macro_f1=round(float(f1_score(ys, pred, average="macro")), 3))
                for c in ["eq", "px", "su"]:
                    t = (ts == c) & (ys == CLS.index(c))
                    r[f"n_{c}"] = int(t.sum())
                    for c2 in ["eq", "px", "su", "no"]:
                        r[f"{c}->{c2}"] = round(float((pred[t] == CLS.index(c2)).mean()), 3)
                out.append(r); print(r, flush=True)
    df = pd.DataFrame(out); df.to_csv(os.path.join(a.out, "eval_snr.csv"), index=False)
    for v in ["su->px", "px->su"]:
        print(v); print(df.pivot(index="snr", columns=["stations", "model"], values=v).reindex([t for t, _ in sets]).to_string())


if __name__ == "__main__":
    main()
