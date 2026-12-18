import sys, importlib.util, numpy as np, pandas as pd, time
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O = load("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/locators_old.py", "lo")
N = load("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/locators_new.py", "ln")
d = "/data/wsd01/ak287/locate/days/2022-08-10/"
sta = O.stations()
c = pd.read_csv(d + "cand.csv").merge(sta, on=["net", "sta"])
for i, (eid, g) in enumerate(c.groupby("id")):
    if i >= 8: break
    a = O.pick_loc(g, np.random.default_rng(0)); b = N.pick_loc(g, np.random.default_rng(0))
    print(eid, None if a is None else (round(a["lat"], 5), a["boot_med_km"], a["boot_90_km"]), None if b is None else (round(b["lat"], 5), b["boot_med_km"], b["boot_90_km"]))
e = pd.read_csv(d + "env_times.csv").merge(sta, on=["net", "sta"])
t = time.time(); n = 0
for i, (eid, g) in enumerate(e.groupby("id")):
    if i >= 20: break
    r = N.time_loc(g.assign(t=g.t_env_onset), boot=200)
    if r: n += 1; print(eid, r["n_sta"], round(r["boot_med_km"], 2), round(r["boot_90_km"], 2))
print("time_loc boot", (time.time() - t) / 20, "s/event", n)
