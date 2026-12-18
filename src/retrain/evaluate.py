"""Compare the deployed QuakeXNet v3 with a retrained model on the held-out test split (2021-2022 events).

Every test trace is cut with the onset at -30..90 s in 5 s steps (labels as in train.py: coda-only windows
below CODA_DB become noise). Reports, per model: macro F1 and px/su F1 over all positions and over the old
training range (5-40 s), the share of true px called su by position, and the confusion matrix.
Note: v3 was trained on PNWML up to its own cut, so test events may be in-sample for v3 but never for the new model.

Run with the surface env:  python src/retrain/evaluate.py --data ... --model models/quakexnet_v4/best.pt --out ...
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from train import load, Prep, Sampler, predict, CLS, CODA_DB
from load_model import load_quakexnet
from sklearn.metrics import f1_score, confusion_matrix

POS = list(range(-30, 91, 5))


def scores(y, p, pos, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    pred = p.argmax(1)
    k = m & np.isin(y, [1, 3])
    return dict(n=int(m.sum()), macro_f1=round(float(f1_score(y[m], pred[m], average="macro")), 4),
                pxsu_f1=round(float(f1_score(y[k], pred[k], labels=[1, 3], average="macro")), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    ev, X, env, nz, N = load(a.data)
    s = Sampler(ev, X, env, nz, N, a.split, dev, 0)
    rows, starts, y, pos, tcls = [], [], [], [], []
    for c in ["eq", "px", "su"]:
        for i in s.idx[c]:
            for o in POS:
                r = s.event_window(i, o)
                if r is not None:
                    rows.append(i); starts.append(r[0]); pos.append(o); tcls.append(c)
                    y.append(CLS.index(c) if r[1] else CLS.index("no"))
    rng = np.random.default_rng(0)
    nr = rng.choice(s.nidx, min(len(s.nidx), 5000), replace=False)
    y = np.concatenate([y, np.full(len(nr), CLS.index("no"))])
    pos = np.concatenate([pos, np.full(len(nr), np.nan)]); tcls = np.concatenate([tcls, ["no"] * len(nr)])

    models = {"v3": load_quakexnet(device=dev)}
    new = load_quakexnet(device=dev); new.load_state_dict(torch.load(a.model, map_location=dev)); models["new"] = new.eval()
    res, curves = {}, {}
    for name, m in models.items():
        p = predict(m, Prep(m, dev), s, rows, starts, nr)
        np.save(os.path.join(a.out, f"probs_{name}.npy"), p.astype(np.float16))
        tr = (pos >= 5) & (pos <= 40)
        res[name] = dict(all=scores(y, p, pos), training_range=scores(y, p, pos, tr | np.isnan(pos)),
                         outside=scores(y, p, pos, ~tr | np.isnan(pos)),
                         confusion=confusion_matrix(y, p.argmax(1), labels=range(4)).tolist())
        curves[name] = {c: {n: [float(np.mean(p[(tcls == c) & (pos == o), j])) for o in POS] for j, n in enumerate(CLS)}
                        for c in ["eq", "px", "su"]}
        pred = p.argmax(1)
        res[name]["px_called_su_by_pos"] = {int(o): round(float((pred[(tcls == "px") & (pos == o) & (y == 1)] == 3).mean()), 3) for o in POS}
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "confusion"}), flush=True)
    meta = dict(split=a.split, n_traces={c: int(len(s.idx[c])) for c in s.idx}, n_noise=int(len(nr)), positions=POS,
                coda_db=CODA_DB, label_counts={CLS[k]: int((y == k).sum()) for k in range(4)})
    json.dump(dict(meta=meta, results=res, curves=curves), open(os.path.join(a.out, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
