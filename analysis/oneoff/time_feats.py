import time, os, sys
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from event_net import event_feats
keep=set(os.environ["RELABEL_STATIONS"].split(","))
for day in ["2012-06-10","2020-06-10","2025-06-10"]:
    t=time.time(); e=event_feats(f"/data/wsd01/ak287/relabel_v3/days/{day}","v13",keep); print(day,len(e),round(time.time()-t,2),"s", flush=True)
