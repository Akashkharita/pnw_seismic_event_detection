"""Is the new event-level model (v13 + amplitude + pickers) confusing eq and su at the summit? Two checks against PNSN:
(1) PNSN analyst-labelled eq and su near the summit, scored with leave-one-year-out CV (and test A alone);
(2) test B summit events (no label) matched in time to the full PNSN/USGS ComCat earthquake list.
usage: OMP_NUM_THREADS=4 python summit_eq_su_check.py [comcat.csv]"""
import os, sys, io
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, requests
from event_net import event_feats
from pick_summit import km
from sklearn.ensemble import HistGradientBoostingClassifier

EN, ES = "/data/wsd01/ak287/event_net", "/data/wsd01/ak287/event_net_summit"
CL = ["eq", "px", "su"]
Q = None
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]; PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
TOL = 60                                                    # s, same as test B's earthquake filter
COMCAT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EN, "comcat_rainier_2010_2022.csv")

f = event_feats(EN, "v13"); sm = event_feats(ES, "v13")
cols = [c for c in f if c.startswith("q_")] + AMP + PICK
def fit(tr):
    y = tr.cls.map(CL.index)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
f["cv"] = None
for yr in sorted(f.year.unique()):
    k = f.year == yr
    f.loc[k, "cv"] = np.array(CL)[fit(f[~k]).predict(f.loc[k, cols])]
clf = fit(f[f.split == "train"])                            # the model used in the fair eval (trained 2010-2020)
f["fair"] = np.array(CL)[clf.predict(f[cols])]
sm["pred"] = np.array(CL)[clf.predict(sm[cols])]
f["tref"] = pd.to_datetime(f.tref, utc=True, format="ISO8601"); sm["tref"] = pd.to_datetime(sm.tref, utc=True, format="ISO8601")
strength = lambda d: pd.cut(d.n_snr10, [-1, 3, 7, 99], labels=["weak <=3", "mid 4-7", "strong >=8"]).astype(str)
f["strength"] = strength(f); sm["strength"] = strength(sm)

# where each PNSN event is: eq from the comcat metadata; su (no location in PNSN exotic metadata) from our own catalog
# (D.pkl, amploc location) matched in time
c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                usecols=["event_id", "source_latitude_deg", "source_longitude_deg", "source_depth_km"]).drop_duplicates("event_id")
c["d_km"] = km(c.source_latitude_deg, c.source_longitude_deg)
f["eid"] = f.id.str.split("_", n=1).str[1]
f = f.merge(c[["event_id", "d_km", "source_depth_km"]], left_on="eid", right_on="event_id", how="left")
D = pd.read_csv(os.path.join(EN, "D_loc.csv"))                 # data/px_review/D.pkl columns (amploc env pickle)
D["t"] = pd.to_datetime(D.rounded_start, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
D = D.sort_values("t")
su = f[f.cls == "su"][["tref"]].reset_index().sort_values("tref")
m = pd.merge_asof(su, D[["t", "dist_from_summit_km"]], left_on="tref", right_on="t", direction="nearest", tolerance=pd.Timedelta(TOL, "s"))
f.loc[m["index"], "d_cat_km"] = m.dist_from_summit_km.to_numpy()
f["d"] = np.where(f.cls == "su", f.d_cat_km, f.d_km)

L = []
def conf(d, col, title):
    t = pd.crosstab(d.cls, d[col], normalize="index").reindex(columns=CL, fill_value=0).round(3)
    t["n"] = d.cls.value_counts()
    L.append(f"\n{title}\n{t.to_string()}")
for r in [5, 10]:
    near = f[(f.source == "pnsn") & f.cls.isin(["eq", "su"]) & (f.d <= r)]
    conf(near, "cv", f"(1) PNSN eq + su within {r} km of the summit, 2010-2022, leave-one-year-out CV")
    for s in ["weak <=3", "mid 4-7", "strong >=8"]:
        conf(near[near.strength == s], "cv", f"    ... strength {s}")
    conf(near[near.split == "test"], "fair", f"(1b) same, test A only (2021-22, model trained on 2010-2020)")
nl = f[(f.source == "pnsn") & (f.cls == "su")]
L.append(f"\nPNSN su with a catalog location: {nl.d_cat_km.notna().sum()} of {len(nl)}; eq with a location: "
         f"{f[(f.source == 'pnsn') & (f.cls == 'eq')].d_km.notna().sum()}")
eqn = f[(f.source == "pnsn") & (f.cls == "eq") & (f.d <= 10)]
L.append("summit eq (<=10 km) called su, depth km: " + eqn[eqn.cv == "su"].source_depth_km.describe().round(1).to_string().replace("\n", ", ")
         + "\nsummit eq (<=10 km) called eq, depth km: " + eqn[eqn.cv == "eq"].source_depth_km.describe().round(1).to_string().replace("\n", ", "))

# (2) test B against the full ComCat (USGS) list; test B removed matches only from the PNWML copy, which is incomplete
if not os.path.exists(COMCAT):
    r = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query", timeout=120, params=dict(
        format="csv", starttime="2010-01-01", endtime="2023-01-01", latitude=46.853, longitude=-121.760, maxradiuskm=30, minmagnitude=-3))
    pd.read_csv(io.StringIO(r.text)).to_csv(COMCAT, index=False)
cc = pd.read_csv(COMCAT); cc["t"] = pd.to_datetime(cc.time, utc=True, format="ISO8601")
cc["d"] = km(cc.latitude, cc.longitude); cc = cc[cc.type == "earthquake"].sort_values("t")
b = sm[sm.in_random.astype(bool)].reset_index(drop=True).sort_values("tref")
b = pd.merge_asof(b, cc[["t", "d", "depth", "mag"]], left_on="tref", right_on="t", direction="nearest", tolerance=pd.Timedelta(TOL, "s"))
b["match"] = np.where(b.t.isna(), "no ComCat eq", np.where(b.d <= 5, "ComCat eq <=5 km", "ComCat eq 5-30 km"))
t = pd.crosstab(b.match, b.pred).reindex(columns=CL, fill_value=0); t["n"] = t.sum(1)
L.append(f"\n(2) test B random summit events ({len(b)}) vs full ComCat earthquakes (<=30 km, +-{TOL} s); model label counts\n{t.to_string()}")
e = b[b.pred == "eq"]
L.append(f"model eq: {len(e)}, of which a ComCat eq: {e.t.notna().sum()} ({e.t.notna().mean():.0%}); "
         f"ComCat-matched events called eq: {(b[b.t.notna()].pred == 'eq').mean():.0%}")
L.append("model eq by strength: " + e.strength.value_counts().to_dict().__str__() + "; all test B: " + b.strength.value_counts().to_dict().__str__())
L.append("matched ComCat eq, magnitude: " + b[b.t.notna()].groupby("pred").mag.median().round(2).to_dict().__str__())
L.append(f"\nfeature medians (S-P s, S picks, stations >=10 dB):\n" + pd.concat([
    f[(f.source == "pnsn") & f.cls.isin(["eq", "su"]) & (f.d <= 10)].groupby("cls")[["sp_med", "nS", "n_snr10"]].median().rename(index=lambda x: f"PNSN {x} <=10 km"),
    b.groupby(["match", "pred"])[["sp_med", "nS", "n_snr10"]].median().pipe(lambda t: t.set_axis([f"B {a} -> {p}" for a, p in t.index]))]).round(2).to_string())
out = "\n".join(L); print(out)
open(os.path.join(EN, "summit_eq_su.txt"), "w").write(out + "\n")
