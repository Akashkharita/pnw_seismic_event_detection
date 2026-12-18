import sys, os, time
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/subtype")
import pandas as pd, infra_bisl as B
E = pd.read_csv(f"{B.O}/events.csv")
r = E[E.id.astype(str) == sys.argv[1]].iloc[0].to_dict()
t = time.time(); B._dets_one(r); print(sys.argv[1], "done", round(time.time() - t), "s", flush=True)
