"""
relabel_ties.py
---------------
Fix the event label on vote ties.

gen_com_events_v3.py labels each event with x.mode().iloc[0], which on a tie
returns the alphabetically first class (eq < noise < px < su). So a 2 px / 2 su
event is always called px, never su.

New rule: majority vote; on a tie, take the tied class with the highest
single-station max_prob. all_classes is stored in descending max_prob order
(detections are sorted by max_prob before aggregation; checked against raw
detections on 5 days, 1326/1326 events), so the first tied class in
all_classes is the max-probability one.

Writes new files next to the originals; the originals are untouched.
    data/master_catalog_relabeled.csv
    data/catalog_output/enveloc_located_all_relabeled.csv
New columns: final_class, tie (bool), tie_with ("px+su"), relabeled (bool).
"""
import ast
from collections import Counter

import pandas as pd

MASTER = "data/master_catalog.csv"
LOCATED = "data/catalog_output/enveloc_located_all.csv"


def final_label(classes):
    c = Counter(classes)
    top = max(c.values())
    tied = {k for k, v in c.items() if v == top}
    label = next(k for k in classes if k in tied)
    return label, len(tied) > 1, "+".join(sorted(tied))


M = pd.read_csv(MASTER)
out = M.all_classes.map(lambda s: final_label(ast.literal_eval(s)))
M["final_class"] = [o[0] for o in out]
M["tie"] = [o[1] for o in out]
M["tie_with"] = [o[2] for o in out]
M["relabeled"] = M.final_class != M.most_common_class
assert not M.loc[~M.tie, "relabeled"].any(), "non-tie event changed label"
M.to_csv(MASTER.replace(".csv", "_relabeled.csv"), index=False)

L = pd.read_csv(LOCATED)
L = L.merge(M[["event_id", "final_class", "tie", "tie_with", "relabeled"]], on="event_id", how="left", validate="1:1")
assert L.final_class.notna().all(), "located event missing from master"
L.to_csv(LOCATED.replace(".csv", "_relabeled.csv"), index=False)

for name, df in [("master", M), ("located", L)]:
    print(f"\n=== {name}: {len(df):,} events | ties {df.tie.sum():,} ({df.tie.mean():.1%}) | relabeled {df.relabeled.sum():,} ({df.relabeled.mean():.1%})")
    print(pd.crosstab(df.most_common_class, df.final_class, margins=True).to_string())
    print("top ties:", df[df.tie].tie_with.value_counts().head(6).to_dict())
