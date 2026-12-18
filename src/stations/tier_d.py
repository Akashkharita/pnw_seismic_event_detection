"""Tier D of catalog v3: association groups (>= 3 of 16 stations with a detection peak inside the 80 s window) that the
split step could not turn into an event: no TAU s window (event_split.py) holds envelope onsets from >= 3 stations.
Kept in a separate file (user, 25 Nov 2026) so small real events are not lost; no stage-2 label, no location.
  reason   quiet      no station rises >= MIN_DB over its own background (event_split.picks finds nothing)
           few        1-2 stations rise
           scattered  >= 3 stations rise, but never 3 inside one TAU s window
  n_loud   stations with an envelope onset; best_n = most stations inside one TAU s window (<= 2 by definition)
  ~/miniconda3/envs/surface/bin/python src/stations/tier_d.py /data/wsd01/ak287/catalog_v3
"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import event_split as ES

D = sys.argv[1]; ENV = os.path.join(D, "env")


def one(args):
    eid, stas, a, b = args
    P = sorted((t, sta) for sta in stas for t, _ in ES.picks(ENV, sta, a, b))
    loud = len({s for _, s in P})
    best = max((len({s for t, s in P if t0 <= t <= t0 + ES.TAU}) for t0, _ in P), default=0)
    return eid, loud, best, ("quiet" if loud == 0 else "few" if loud < 3 else "scattered")


if __name__ == "__main__":
    E = pd.read_csv(os.path.join(D, "catalog", "events.csv"))
    S = pd.read_csv(os.path.join(D, "split", "split.csv"))
    G = E[E.event_id.isin(S[S.onset.isna()].event_id)].copy()
    t1 = pd.to_datetime(G.t_first, utc=True, format="ISO8601").astype("int64") / 1e9
    t2 = pd.to_datetime(G.t_last, utc=True, format="ISO8601").astype("int64") / 1e9
    jobs = [(r.event_id, r.stations.split(","), x - ES.PRE_S, y + ES.POST_S) for r, x, y in zip(G.itertuples(), t1, t2)]
    with Pool(12) as p:
        R = pd.DataFrame(p.imap(one, jobs, chunksize=200), columns=["group_id", "n_loud", "best_n", "reason"])
    out = G.rename(columns={"event_id": "group_id", "t_first": "t_first_peak", "t_last": "t_last_peak", "n_sta": "n_sta_detected",
                            "label": "stage1_vote", "s_eq": "stage1_s_eq", "s_px": "stage1_s_px", "s_su": "stage1_s_su"})
    out = out[["group_id", "t_first_peak", "t_last_peak", "n_sta_detected", "stations", "stage1_vote", "stage1_s_su", "stage1_s_eq", "stage1_s_px"]].merge(R, on="group_id")
    out.insert(0, "tier", "D")
    os.makedirs(os.path.join(D, "tierD"), exist_ok=True)
    out.to_csv(os.path.join(D, "tierD", "catalog_v3_tierD.csv"), index=False, float_format="%.4f")
    print(len(out), "tier D groups;", out.reason.value_counts().to_dict(), "; n_sta_detected", out.n_sta_detected.clip(upper=6).value_counts().sort_index().to_dict())
