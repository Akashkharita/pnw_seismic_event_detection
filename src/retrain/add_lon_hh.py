"""Add UW.LON to the detecting stations of catalog_v2 events from 2019-06-20, from the detection rerun on its HH
seismometer (/data/wsd01/ak287/lon_hh/detections).

From 2019-06-20 the saved station lists gave UW.LON channel EN (the strong-motion accelerometer) after its
seismometer moved from BH to HH, so the GPU detection run found 1-4 LON detections a day instead of ~40. The relabel
run (labels, locations, amplitudes) reads HH and is not affected; only the catalog's `stations` lists miss LON.
Rebuilding the 2019-25 association would renumber every event for little gain (at most ~2,300 new events of 875k),
so instead each HH detection that falls inside an existing event joins it:
  a detection (eq/px/su) whose peak lies in [t_first - PAD, t_last + PAD] of an event that does not list UW.LON
  joins the event whose `t` is nearest; an event takes at most one LON detection (one vote per station).
`stations` and `n_sta` are updated, `lon_hh` marks the events that gained LON. The labels are not changed.

  ~/miniconda3/envs/amploc/bin/python src/retrain/add_lon_hh.py
Out: data/catalog_v2/events.csv (in place; backup /data/wsd01/ak287/regen_2026-11-10/backup/events_catalog_v2.csv),
     /data/wsd01/ak287/lon_hh/lon_hh_members.csv (event_id, peak_time, class, snr)
"""
import os, glob, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv")
BACKUP = "/data/wsd01/ak287/regen_2026-11-10/backup/events_catalog_v2.csv"
DET = "/data/wsd01/ak287/lon_hh/detections"
OUT = "/data/wsd01/ak287/lon_hh/lon_hh_members.csv"
START, PAD = "2019-06-20", 30.0


def main():
    if not os.path.exists(BACKUP):
        os.makedirs(os.path.dirname(BACKUP), exist_ok=True)
        shutil.copy2(EV, BACKUP)
    E = pd.read_csv(BACKUP)                                   # always patch the original, so reruns give the same file
    L = pd.concat([pd.read_csv(f, usecols=["class", "peak_time", "snr"]) for f in sorted(glob.glob(os.path.join(DET, "20*", "UW.LON_*_events.csv")))
                   if os.path.getsize(f) > 60], ignore_index=True)
    L = L[L["class"].isin(["eq", "px", "su"])]
    L["tp"] = pd.to_datetime(L.peak_time, utc=True, format="ISO8601").astype("int64") / 1e9
    L = L.sort_values("tp").reset_index(drop=True)
    sec = lambda c: pd.to_datetime(E[c], utc=True, format="ISO8601").astype("int64") / 1e9
    t, t0, t1 = sec("t"), sec("t_first"), sec("t_last")
    cand = (t >= pd.Timestamp(START, tz="UTC").timestamp() - 3600) & ~E.stations.fillna("").str.split(",").map(lambda s: "UW.LON" in s)
    idx = np.where(cand)[0]
    order = idx[np.argsort(t.to_numpy()[idx])]
    te, a, b = t.to_numpy()[order], t0.to_numpy()[order] - PAD, t1.to_numpy()[order] + PAD
    taken, rows = {}, []
    span = float(np.max(b - a)) if len(order) else 0.0
    for k, tp in enumerate(L.tp.to_numpy()):
        i, j = np.searchsorted(te, tp - span), np.searchsorted(te, tp + span)
        best = None
        for m in range(i, j):
            if a[m] <= tp <= b[m] and order[m] not in taken and (best is None or abs(te[m] - tp) < abs(te[best] - tp)):
                best = m
        if best is not None:
            taken[order[best]] = k
            rows.append(dict(event_id=int(E.event_id.iat[order[best]]), peak_time=L.peak_time.iat[k], **{"class": L["class"].iat[k]}, snr=round(float(L.snr.iat[k]), 2)))
    add = np.zeros(len(E), bool); add[list(taken)] = True
    E["lon_hh"] = add
    E.loc[add, "stations"] = E.loc[add, "stations"].fillna("").map(lambda s: ",".join(sorted(set(filter(None, s.split(","))) | {"UW.LON"})))
    E.loc[add, "n_sta"] = E.loc[add, "n_sta"] + 1
    tmp = EV + ".tmp"
    E.to_csv(tmp, index=False); os.replace(tmp, EV)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{len(L)} LON HH detections; {add.sum()} events gained UW.LON (of {cand.sum()} candidates since {START}); "
          f"{len(L) - add.sum()} detections joined no event")


if __name__ == "__main__":
    main()
