"""Event features (event_net.event_feats v13) of every catalog px, for the px clean-up tests (px_review.py findings).

    OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/retrain/px_feats.py
Out: /data/wsd01/ak287/px_fix/px_feats.pkl
"""
import os, sys
from multiprocessing import get_context
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RELABEL = "/data/wsd01/ak287/relabel/days"


def one(args):
    from event_net import event_feats
    day, ids = args
    f = event_feats(os.path.join(RELABEL, day), "v13")
    return f[f.id.isin(ids)]


if __name__ == "__main__":
    L = pd.read_pickle("/data/wsd01/ak287/live/labels.pkl")
    L = L[L.id.notna() & (L.label == "px")]
    with get_context("spawn").Pool(24) as p:
        F = pd.concat(p.map(one, [(d, set(g.id)) for d, g in L.groupby("day")], chunksize=8))
    F.to_pickle("/data/wsd01/ak287/px_fix/px_feats.pkl")
    print(len(F))
