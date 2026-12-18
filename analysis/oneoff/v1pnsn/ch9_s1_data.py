import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/magnitude")
import magnitude as MG
A, L, cal = MG.load()
C = json.load(open("/data/wsd01/ak287/magnitude/coefs.json"))
ev = A[A.id == "v2_873042"].copy(); ev["Mj"] = MG.station_mag(ev, C); ev["site"] = ev.station.map(C["site"])
ev.to_csv(sys.argv[1] + "/ex_amps.csv", index=False)
P = A[(A.loc_basis == "ComCat") & (A.snr_db >= MG.SNR_FIT)].merge(cal[cal.dist <= MG.R_CAL], on="id"); P = P[P.magType.isin(["ml"])]
out = MG.apply(A[A.id.isin(P.id.unique())], C).merge(cal[["id", "M_ref"]], on="id")
out.to_csv(sys.argv[1] + "/cal_M.csv", index=False)
print(len(ev), out.shape, (out.M - out.M_ref).describe())
