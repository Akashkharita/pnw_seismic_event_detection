import pandas as pd, numpy as np, json
W2 = "/data/wsd01/ak287/helicorder_sel"
wl = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"]); wl = wl[wl.Subnet == "Rainier"]
wt = wl["Signal Start (UTC)"].astype("int64").values / 1e9
k = (wt >= pd.Timestamp("2026-11-13").timestamp()) & (wt < pd.Timestamp("2026-11-20").timestamp()); wt = wt[k]; wlab = wl.Label.values[k]
def caught(on, w):
    on = np.sort(on); i = np.searchsorted(on, w - 20); return (i < len(on)) & (on[np.minimum(i, len(on) - 1)] <= w + 40)
out = []
for M, T in [("first", 12), ("first", 15), ("first", 20), ("best", 12), ("best", 15), ("best", 20)]:
    E = pd.read_csv(f"{W2}/split_{M}_{T}/catalog_split/events.csv")
    r = dict(mode=M, tau=T, n3=len(E), n5=int((E.n_sta >= 5).sum()), n8=int((E.n_sta >= 8).sum()))
    for n in (3, 5, 8):
        on = E[E.n_sta >= n].onset.values
        r[f"wes{n}"] = int(caught(on, wt).sum()); r[f"ch{n}"] = round(float(np.mean([caught(on, wt + s * 60).sum() for s in (-13, -7, 7, 13)])), 1)
    # per Wes event: largest station count among events in its box, and how many pieces it is in
    mx, pcs = [], []
    for w in wt:
        x = E[(E.onset >= w - 20) & (E.onset <= w + 40)]
        mx.append(x.n_sta.max() if len(x) else 0); pcs.append(len(x))
    r["wes_med_sta"] = float(np.median(mx)); r["wes_split2"] = int((np.array(pcs) >= 2).sum())
    out.append(r); print(r)
json.dump(out, open("/home/ak287/pnw_seismic_event_detection/dashboard/qa/data/tau_grid.json", "w"))
