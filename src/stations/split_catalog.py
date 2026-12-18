"""Catalog of the sub-events found by event_split.py (one row per sub-event with >= 3 core stations), in the column layout
associate_catalog.py writes, so relabel_stream.py (stage 2) and dashboard/helicorder/export.py can read it.
  t = onset + relabel_stream.T_OFF (relabel takes tref = t - T_OFF, i.e. the onset); n_sta = core stations;
  label = the parent group's stage-1 vote; members = the parent's member rows for the core stations.
Duplicates: two sub-events whose onsets are <= DUP_S apart and that share >= DUP_SHARE of the smaller one's stations
are one event (overlapping groups from the association, or a weak early cluster before the main arrival); the one
with fewer core stations is dropped (ties: the later one). Checked by eye on 6 cases (23 Nov 2026): pairs 13 s apart
were one event; summit events 21 s and ~50 s apart were separate.
  ~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat <group catalog dir> --split <split.csv> --out <dir>
"""
import os, argparse
import numpy as np, pandas as pd

T_OFF = 25
DUP_S, DUP_SHARE = 15.0, 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--cat", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
E = pd.read_csv(os.path.join(a.cat, "events.csv")).set_index("event_id")
M = pd.read_csv(os.path.join(a.cat, "members.csv.gz"))
S = pd.read_csv(a.split).dropna(subset=["onset"]).sort_values("onset").reset_index(drop=True)
sets = [set(x.split(",")) for x in S.stations]
drop = set()
for i in range(len(S)):
    for j in range(i + 1, len(S)):
        if S.onset[j] - S.onset[i] > DUP_S:
            break
        if i in drop or j in drop:
            continue
        if len(sets[i] & sets[j]) >= DUP_SHARE * min(len(sets[i]), len(sets[j])):
            drop.add(j if S.n_core[j] <= S.n_core[i] else i)
print(f"duplicates dropped: {len(drop)} of {len(S)}")
S = S.drop(index=sorted(drop)).reset_index(drop=True)
S["new_id"] = np.arange(len(S))
on = pd.to_datetime(S.onset, unit="s", utc=True)
P = E.loc[S.event_id]
out = pd.DataFrame(dict(event_id=S.new_id, t=(on + pd.Timedelta(T_OFF, "s")).astype(str), t_first=on.astype(str), t_last=on.astype(str),
                        n_sta=S.n_core, s_eq=P.s_eq.values, s_px=P.s_px.values, s_su=P.s_su.values, label=P.label.values, score=P.score.values,
                        stations=S.stations, merged=False, onset=S.onset, parent=S.event_id, k=S.k, n_sub=S.n_sub, sizes=S.sizes,
                        n_members=S.n_members))
core = S[["event_id", "new_id", "stations"]].assign(sta=S.stations.str.split(",")).explode("sta")[["event_id", "new_id", "sta"]]
mem = M.merge(core, on=["event_id", "sta"]).drop(columns="event_id").rename(columns={"new_id": "event_id"})
mem = mem[M.columns.tolist()].sort_values("event_id", kind="stable")
os.makedirs(a.out, exist_ok=True)
out.to_csv(os.path.join(a.out, "events.csv"), index=False)
mem.to_csv(os.path.join(a.out, "members.csv.gz"), index=False)
print(len(out), "sub-events from", S.event_id.nunique(), "groups; n_core:", out.n_sta.value_counts().sort_index().to_dict())
