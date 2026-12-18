import pandas as pd, numpy as np
W2 = "/data/wsd01/ak287/helicorder_sel"
wl = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"]); wl = wl[wl.Subnet == "Rainier"]
wt = wl["Signal Start (UTC)"].dt.tz_localize(None).astype("int64").values / 1e9 if wl["Signal Start (UTC)"].dt.tz is None else wl["Signal Start (UTC)"].astype("int64").values / 1e9
wt = wt[(wt >= pd.Timestamp("2026-11-13").timestamp()) & (wt < pd.Timestamp("2026-11-20").timestamp())]
def caught(on, w):   # Wes event caught if some event onset is within -20/+40 s of his signal start
    on = np.sort(on); i = np.searchsorted(on, w - 20); return int(((i < len(on)) & (on[np.minimum(i, len(on) - 1)] <= w + 40)).sum())
for T in (12, 15):
    E = pd.read_csv(f"{W2}/tau{T}/catalog_split/events.csv")
    row = [f"tau {T}:"]
    for n in (3, 4, 5, 6, 8):
        on = E[E.n_sta >= n].onset.values
        ch = np.mean([caught(on, wt + s * 60) for s in (-13, -7, 7, 13)])
        row.append(f"n>={n}: {len(on)} ev, Wes {caught(on, wt)}/{len(wt)}, chance {ch:.1f}")
    print(" | ".join(row))
def which(on, w):
    on = np.sort(on); i = np.searchsorted(on, w - 20); return (i < len(on)) & (on[np.minimum(i, len(on) - 1)] <= w + 40)
A = pd.read_csv(f"{W2}/tau12/catalog_split/events.csv"); B = pd.read_csv(f"{W2}/tau15/catalog_split/events.csv")
for n in (5, 8):
    a = which(A[A.n_sta >= n].onset.values, wt); b = which(B[B.n_sta >= n].onset.values, wt)
    for k in np.flatnonzero(a != b):
        w = wt[k]; near = lambda E: E[(E.onset > w - 120) & (E.onset < w + 120)][["onset", "n_sta", "stations", "parent", "k"]].assign(dt=lambda d: (d.onset - w).round(1))
        print(f"\nn>={n} Wes {pd.Timestamp(w, unit='s')} label {wl.Label.values[(wl['Signal Start (UTC)'].astype('int64').values/1e9 == w) if False else 0]} lost-in-15={a[k]}")
        print(" tau12:\n", near(A).to_string()); print(" tau15:\n", near(B).to_string())
