import numpy as np, pandas as pd
R = pd.read_csv("amp_ref.csv")
P = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_pnsn.csv")[["evid", "lat", "lon"]].drop_duplicates("evid")
R = R.merge(P, on="evid").drop_duplicates("id")
W = pd.concat([pd.read_csv(f"/data/wsd01/ak287/locate/days/{d}/amploc_windows.csv").query("id in @ids")
               for d, ids in R.groupby("day").id.apply(list).items()])
W = W[W.freq == 6].drop_duplicates(["id", "win"]).merge(R[["id", "lat", "lon"]], on="id")
km = lambda a, b, c, d: np.hypot((a - c) * 111.2, (b - d) * 111.2 * np.cos(np.radians(46.85)))
W["err"] = km(W.latitude, W.longitude, W.lat, W.lon)
W["ok"] = W.n_snr2 >= 5
print("refs", R.id.nunique(), "windows rows", len(W))
t = W.groupby("win").agg(n_loc=("id", "size"), med_all=("err", "median"), n_gated=("ok", "sum"),
                         med_gated=("err", lambda e: e[W.loc[e.index, "ok"]].median()), med_snr2=("n_snr2", "median"))
print(t.round(2))
g = W[W.ok]
# per event: first gated, strongest gated, best-A0 ungated, window 0 ungated
f = g.sort_values("win").groupby("id").first().err
s = g.loc[g.groupby("id").amplitude.idxmax()].set_index("id").err
u = W.loc[W.groupby("id").amplitude.idxmax()].set_index("id").err
w0 = W[W.win == 0].set_index("id").err
print("first gated", f.median(), len(f), "| strongest gated", s.median(), len(s),
      "| strongest ungated", u[s.index].median(), "| win0 ungated (same evts)", w0.reindex(s.index).median(), w0.reindex(s.index).notna().sum())
# low-SNR windows (mostly noise): windows with n_snr2 < 3 on these events
nz = W[(W.n_snr2 < 3) & W.id.isin(s.index)]
print("mostly-noise windows (n_snr2<3):", len(nz), "median err", nz.err.median(), "events", nz.id.nunique())
