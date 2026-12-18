# Wes labels vs. sub-events after splitting: is n_core (stations sharing the dominant transient within 12 s) a better cut than n_sta?
import pandas as pd, numpy as np
d = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"])
w = d[d.Subnet == "Rainier"].copy(); w["t"] = w["Signal Start (UTC)"].dt.tz_localize("UTC").astype("int64") / 1e9
w = w[(w.t >= pd.Timestamp("2026-11-13", tz="UTC").timestamp()) & (w.t < pd.Timestamp("2026-11-20", tz="UTC").timestamp())]
S = pd.read_csv("/data/wsd01/ak287/helicorder_sel/split/split.csv").dropna(subset=["onset"])
E = pd.read_csv("/data/wsd01/ak287/helicorder_sel/catalog/events.csv").set_index("event_id")
# a sub-event is a point in time: match a Wes signal start within -20 .. +40 s of its onset
on = S.onset.values
def caught(times, k, col="n_core"):
    m = S[col].values >= k
    return int(sum(np.any(m & (on - 20 <= t) & (on + 40 >= t)) for t in times))
print("sub-events:", len(S), "(dominant", (S.k == 0).sum(), ")")
for k in [3, 4, 5, 6, 7, 8]:
    kept = int((S.n_core >= k).sum())
    got = caught(w.t, k); null = np.mean([caught(w.t + s * 60, k) for s in (-13, -7, 7, 13)])
    print(f"n_core >= {k}: keep {kept:5d} sub-events; Wes caught {got}/84 (chance {null:.1f})")
print("\nsame 60 s matching box, groups before splitting (anchored at the first detection, -30 .. +30 s):")
E2 = E.reset_index(); a = pd.to_datetime(E2.t_first, utc=True, format="ISO8601").astype("int64").values / 1e9
for k in [4, 5, 6, 7, 8]:
    m = E2.n_sta.values >= k
    f = lambda times: int(sum(np.any(m & (a - 30 <= t) & (a + 30 >= t)) for t in times))
    print(f"n_sta >= {k}: keep {int(m.sum()):5d} groups; Wes caught {f(w.t)}/84 (chance {np.mean([f(w.t + s * 60) for s in (-13, -7, 7, 13)]):.1f})")
