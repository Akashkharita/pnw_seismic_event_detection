"""Component shortcut test: training su has E/N only ~41% of the time vs px ~71%, so "3-comp -> px" is learnable.
On the test split, take the 3-comp su/px windows and remove E/N (zeros, or copies of Z as PNWML stores Z-only
stations) without retraining. If su->px drops / px->su rises when E/N go away, the model is using the shortcut.

Run with the surface env:  python src/retrain/comp_shortcut.py --data ... --models v6=models/quakexnet_v6/best.pt --out ...
"""
import os, sys, argparse
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from train import load, Prep, Sampler, fixed_set, buried_set, predict_w, CLS
from load_model import load_quakexnet

SUMMIT = {"OBSR", "STAR", "PR04", "RCM", "RCS"}


def comp_type(x):
    """'3c' if E and N carry their own signal, 'zcopy' if they repeat Z, else 'zonly' (zeros)."""
    z = x[2]
    e, n = x[0], x[1]
    if not (e.abs().max() > 0 or n.abs().max() > 0):
        return "zonly"
    if torch.equal(e, z) and torch.equal(n, z):
        return "zcopy"
    return "3c"


def drop_en(W, how):
    W = W.clone()
    if how == "zeros":
        W[:, :2] = 0
    elif how == "zcopy":
        W[:, 0] = W[:, 2]; W[:, 1] = W[:, 2]
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=path; v3 is always included")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    ev, X, env, nz, N = load(a.data)
    s = Sampler(ev, X, env, nz, N, "test", dev, 0)
    rows, starts, y, pos, _ = fixed_set(s, [-10, 0, 10, 25, 40], 0)
    rows, starts = np.asarray(rows), np.asarray(starts)
    cls = ev.cls.to_numpy()[rows]
    keep = np.isin(cls, ["px", "su"]) & (y != CLS.index("no"))     # event actually in the window
    rows, starts, y, cls = rows[keep], starts[keep], y[keep], cls[keep]
    ctype = np.array([comp_type(s.X[r, :, t:t + 5000]) for r, t in zip(rows, starts)])
    summit = np.array([x.split(".")[-1] in SUMMIT for x in ev.sta.to_numpy()[rows]])
    print(pd.crosstab(cls, ctype).to_string(), flush=True)

    models = {"v3": load_quakexnet(device=dev)}
    for nm in a.models:
        k, p = nm.split("=")
        m = load_quakexnet(device=dev); m.load_state_dict(torch.load(p, map_location=dev)); models[k] = m.eval()

    out = []
    for tag, d in [("clean", None), ("12dB", 12)]:
        if d is None:
            W = torch.stack([s.X[r, :, t:t + 5000] for r, t in zip(rows, starts)]); yy = y; m_ok = np.ones(len(y), bool)
        else:
            W, yy, own = buried_set(s, rows, starts, y, snr_db=d, seed=1)
            m_ok = own >= d
        for how in ["orig", "zeros", "zcopy"]:
            Wi = W if how == "orig" else drop_en(W, how)
            for k, m in models.items():
                pred = predict_w(m, Prep(m, dev), Wi).argmax(1)
                for c in ["su", "px"]:
                    for ct in ["3c", "zonly", "zcopy"]:
                        for sub, sm in [("all", np.ones(len(yy), bool)), ("summit", summit)]:
                            t = m_ok & (cls == c) & (ctype == ct) & sm
                            if t.sum() < 10:
                                continue
                            r = dict(snr=tag, intervention=how, model=k, cls=c, comp=ct, stations=sub, n=int(t.sum()))
                            for c2 in ["eq", "px", "su", "no"]:
                                r[f"->{c2}"] = round(float((pred[t] == CLS.index(c2)).mean()), 3)
                            out.append(r)
    df = pd.DataFrame(out); df.to_csv(os.path.join(a.out, "comp_shortcut.csv"), index=False)
    for c, v in [("su", "->px"), ("px", "->su")]:
        print(f"\n{c} {v}  (rows: snr/comp/stations; cols: model/intervention)")
        sub = df[df.cls == c]
        print(sub.pivot_table(index=["snr", "comp", "stations", "n"], columns=["model", "intervention"], values=v).to_string())


if __name__ == "__main__":
    main()
