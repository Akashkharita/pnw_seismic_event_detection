import pandas as pd, numpy as np
W = "/data/wsd01/ak287/helicorder"
d = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)", "Window End (UTC)"])
w = d[(d.Subnet == "Rainier")].copy(); w["t"] = w["Signal Start (UTC)"].dt.tz_localize("UTC")
w = w[(w.t >= "2026-11-13") & (w.t < "2026-11-20")]
E = pd.read_csv(f"{W}/catalog/events.csv"); L = pd.read_csv(f"{W}/relabel/labels.csv")
E = E.merge(L[["event_id", "label", "n_snr10"]].rename(columns={"label": "l2"}), on="event_id", how="left")
E["a"] = pd.to_datetime(E.t_first, utc=True, format="ISO8601") - pd.Timedelta(30, "s"); E["b"] = pd.to_datetime(E.t_last, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
print("Wes Rainier 13-19 Nov:", len(w), w.Label.value_counts().to_dict(), "| ours:", len(E), E.l2.value_counts().to_dict())
def hit(t):
    m = E[(E.a <= t) & (E.b >= t)]
    return m.sort_values("n_sta", ascending=False).iloc[0] if len(m) else None
rows = []
for r in w.itertuples():
    h = hit(r.t); rows.append(dict(wes=r.Label, t=r.t, matched=h is not None, l2=h.l2 if h is not None else None, n_sta=h.n_sta if h is not None else np.nan, snr10=h.n_snr10 if h is not None else np.nan, eid=h.event_id if h is not None else None))
M = pd.DataFrame(rows); M.to_csv("match_wes.csv", index=False)
print("\nrecall by Wes label:\n", M.groupby("wes").matched.agg(["sum", "count"]))
print("\nour stage-2 label for matched:\n", pd.crosstab(M[M.matched].wes, M[M.matched].l2))
print("\nn_sta of matched (Wes) events:", M.n_sta.describe().round(1).to_dict())
E["wes"] = E.event_id.isin(set(M.eid.dropna()))
E["nb"] = pd.cut(E.n_sta, [0, 3, 5, 7, 9, 12, 16, 40]); E["sb"] = pd.cut(E.n_snr10.fillna(0), [-1, 0, 2, 4, 7, 40])
print("\nour events by n_sta: count and share matching a Wes label\n", E.groupby("nb").wes.agg(["count", "sum", "mean"]).round(3))
print("\nby n_snr10\n", E.groupby("sb").wes.agg(["count", "sum", "mean"]).round(3))
print("\nmissed Wes events:\n", M[~M.matched][["wes", "t"]].to_string())
print("\n--- chance check: Wes times shifted by +-7, +-13 min ---")
cov = ((E.b - E.a).dt.total_seconds()).sum() / (7 * 86400); print("box time / week (overlaps counted):", round(cov, 2))
for sh in [-13, -7, 7, 13]:
    hs = [hit(t + pd.Timedelta(sh, "min")) for t in w.t]
    ok = [h for h in hs if h is not None]
    print(sh, "matched", len(ok), "of", len(w), "| matched with n_sta >= 10:", sum(h.n_sta >= 10 for h in ok), "| median n_sta", np.median([h.n_sta for h in ok]) if ok else None)
print("real: matched with n_sta >= 10:", (M.n_sta >= 10).sum())
