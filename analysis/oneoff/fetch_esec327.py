import os, sys, warnings
from multiprocessing import Semaphore
import pandas as pd
warnings.filterwarnings("ignore")
R = "/home/ak287/pnw_seismic_event_detection/src"; sys.path[:0] = [f"{R}/source", f"{R}/subtype"]
import feasibility as FZ, fetch3c as F3, infrasound as IN, full_network_features as FN
FZ.init_worker(Semaphore(4))
e = pd.read_csv("/data/wsd01/ak287/subtype/esec_v4/Events.csv"); e = e[e.Eid.astype(str).str.strip() == "327"].iloc[0]
t0 = pd.Timestamp(e.StartTime, tz="UTC")
r = dict(id="esec327", t0=t0, t1=pd.Timestamp(e.EndTime, tz="UTC"), lat=float(e.Latitude), lon=float(e.Longitude), cls="ice fall", t=t0)
print(r, flush=True)
S = FZ.stations()
FZ.W, FZ.MULTI_STA = "/data/wsd01/ak287/source/epoch/full_net", FN.N_ALL
print("multi", FZ.fetch_one(r, S, "wave_multi"), flush=True)


