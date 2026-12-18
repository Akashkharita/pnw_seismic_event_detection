"""CSV tables for the model report-card dashboard (old v3 vs new event-level classifier), from the fair-eval
reports of event_net.py plus a leave-one-year-out CV and a permutation importance on test A."""
import os, sys, re
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from event_net import event_feats
from pick_summit import km
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

OUT = sys.argv[1]
EN = "/data/wsd01/ak287/event_net"
SETS = ["baseline: mean qxn prob", "qxn only", "qxn+amp", "qxn+amp+pick", "qxn+amp+pick+time", "amp+pick+time (no qxn)"]
STEP = ["Station average (old method)", "QuakeXNet (event-level)", "+ amplitude", "+ pickers", "+ time", "Without QuakeXNet"]
CL = ["eq", "px", "su"]

def parse(p):
    rows = {}
    for ln in open(p).read().splitlines()[4:]:
        t = ln.split()
        if len(t) < 7: continue
        rows[ln[:ln.index(t[-6])].strip()] = [float(v) for v in t[-6:]]
    return pd.DataFrame(rows, index=SETS)

F = {m: parse(f"{EN}{'_v3' if m == 'v3' else ''}/fair_{m}.txt") for m in ["v3", "v6", "v13"]}

lad = []
for m, d in F.items():
    for i, s in enumerate(SETS):
        lad.append(dict(model=m, step=i, set=STEP[i], A_f1=d.loc[s, "A_macro_f1"], B_px=d.loc[s, "B px"], B_px_v3px=d.loc[s, "B px | v3 px"],
                        A_su_px=d.loc[s, "A su->px"], A_px_px=d.loc[s, "A px->px"], A_eq_su=d.loc[s, "A eq->su"]))
pd.DataFrame(lad).to_csv(f"{OUT}/ladder.csv", index=False)

OLD, NEW = ("old", "v3", SETS[0]), ("new", "v13", "qxn+amp+pick")
cf = []
for who, m, s in [OLD, NEW]:
    for a in CL:
        for b in CL:
            cf.append(dict(model=who, true=a, pred=b, share=F[m].loc[s, f"A {a}->{b}"]))
pd.DataFrame(cf).to_csv(f"{OUT}/confusion.csv", index=False)

sp = []
for who, m, s in [OLD, NEW]:
    d = F[m].loc[s]
    for k, v in d.items():
        g = re.match(r"B px \| n10 (\S+) \(n=(\d+)\)", k)
        if g:
            sp.append(dict(model=who, group="strength", split={"<=3": "Weak (≤3 stations)", "4-7": "Mid (4–7)", ">=8": "Strong (≥8)"}[g[1]], order=len([x for x in sp if x["model"] == who and x["group"] == "strength"]), n=int(g[2]), px_share=v))
    for i, (k, lbl) in enumerate([("B px night", "Night (8pm–6am)"), ("B px day", "Day (6am–8pm)")]):
        sp.append(dict(model=who, group="time", split=lbl, order=i, n=np.nan, px_share=d[k]))
pd.DataFrame(sp).to_csv(f"{OUT}/summit_split.csv", index=False)

ast = []                                                       # test A macro F1 by event strength
for who, m, s in [OLD, NEW]:
    for k, v in F[m].loc[s].items():
        g = re.match(r"A macro_f1 \| n10 (\S+) \(n=(\d+)\)", k)
        if g:
            ast.append(dict(model=who, split={"<=3": "Weak (≤3 stations)", "4-7": "Mid (4–7)", ">=8": "Strong (≥8)"}[g[1]], n=int(g[2]), f1=v))
pd.DataFrame(ast).to_csv(f"{OUT}/a_strength.csv", index=False)

# leave-one-year-out CV of the new model; PNSN eq recall by distance and strength
f = event_feats(EN, "v13")
Q = [c for c in f if c.startswith("q_")]
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]; PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
cols = Q + AMP + PICK
fit = lambda tr: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
    tr[cols], tr.cls.map(CL.index), sample_weight=1 / tr.cls.map(tr.cls.value_counts()))
cv = pd.Series(index=f.index, dtype=object)
for yr in sorted(f.year.unique()):
    k = f.year == yr
    cv[k] = np.array(CL)[fit(f[~k]).predict(f.loc[k, cols])]
c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                usecols=["event_id", "source_latitude_deg", "source_longitude_deg"]).drop_duplicates("event_id")
f["pred"] = cv; f["eid"] = f.id.str.split("_", n=1).str[1]
m = f[(f.source == "pnsn") & (f.cls == "eq")].merge(c, left_on="eid", right_on="event_id")
m["dist"] = np.where(km(m.source_latitude_deg, m.source_longitude_deg) <= 22, "Within 22 km of Rainier", "Beyond 22 km")
m["strength"] = pd.cut(m.n_snr10, [-1, 3, 7, 99], labels=["Weak", "Mid", "Strong"]).astype(str)
e = m.groupby(["dist", "strength"]).agg(n=("id", "size"), eq_recall=("pred", lambda p: (p == "eq").mean()),
                                         to_su=("pred", lambda p: (p == "su").mean())).reset_index()
e["key"] = e.dist + " · " + e.strength
e.round(3).to_csv(f"{OUT}/eq_distance.csv", index=False)
far = m[m.dist == "Beyond 22 km"]

# all PNSN px 2010-22: what the new model (CV) and the v3 station average call them, by strength
o = event_feats("/data/wsd01/ak287/event_net_v3", "v3").set_index("id")
p = f[(f.source == "pnsn") & (f.cls == "px")].copy()
p["old"] = np.array(CL)[o.loc[p.id, [f"q_{c}_mean" for c in CL]].fillna(0).to_numpy().argmax(1)]
p["strength"] = pd.cut(p.n_snr10, [-1, 3, 7, 99], labels=["Weak", "Mid", "Strong"]).astype(str)
px = []
for s, g_ in [("All", p)] + [(s, p[p.strength == s]) for s in ["Weak", "Mid", "Strong"]]:
    for who, col in [("new", "pred"), ("old", "old")]:
        px.append(dict(strength=s, model=who, n=len(g_), **{f"to_{c}": round(float((g_[col] == c).mean()), 3) for c in CL},
                       in_train=int((g_.split == "train").sum())))
px = pd.DataFrame(px); px.to_csv(f"{OUT}/px_fate.csv", index=False)
cp = p.merge(c, left_on="eid", right_on="event_id")
px_far = float((km(cp.source_latitude_deg, cp.source_longitude_deg) > 22).mean())
px_dmed = float(np.median(km(cp.source_latitude_deg, cp.source_longitude_deg)))

# permutation importance on test A (analyst labels, not picker-made)
tr = f[f.split == "train"]; A = f[(f.split == "test") & (f.source == "pnsn")]
clf = fit(tr)
pi = permutation_importance(clf, A[cols], A.cls.map(CL.index), n_repeats=10, random_state=0, scoring="f1_macro")
LAB = {"nE": "a4 E picks (nearby stations)", "nS": "volpick S picks (nearby stations)", "sp_med": "S−P time", "nP": "a4 P picks",
       "ps_share": "Stations with both P and S", "p_slowness": "P-pick slowness", "p_corr": "P-pick distance correlation",
       "top_d_summit": "Distance of strongest stations from summit", "amp_decay": "Amplitude decay with distance",
       "amp_corr": "Amplitude–distance correlation", "n_snr10": "Stations with ≥10 dB", "n_det": "Detecting stations"}
grp = lambda c: "QuakeXNet" if c.startswith("q_") else ("Amplitude" if c in AMP else "Pickers")
lab = lambda c: LAB.get(c, "QuakeXNet " + c[2:].replace("_mean", " (average)").replace("_vote", " (vote)").replace("_top3", " (top 3 strongest stations)"))
imp = pd.DataFrame(dict(feature=cols, label=[lab(c) for c in cols], group=[grp(c) for c in cols], f1_drop=pi.importances_mean.round(4)))
imp.sort_values("f1_drop", ascending=False).head(12).to_csv(f"{OUT}/importance.csv", index=False)
g = imp.groupby("group").f1_drop.sum().round(4)

trc = tr.groupby(["source", "cls"]).size()
v13 = F["v13"]
facts = [
    ("old_catalog_summit_px", 0.0836, "Old catalog (v3 vote): share of summit (≤5 km) events labelled px, 2010–2025"),
    ("old_catalog_summit_px_n", 8486, "Old catalog: summit px events"),
    ("old_catalog_summit_n", 101497, "Old catalog: summit (≤5 km) events"),
    ("old_catalog_summit_px_2122", 0.037, "Old catalog px share on the 1,000 random test B events"),
    ("new_summit_px", v13.loc["qxn+amp+pick", "B px"], "New model: summit px share, 1,000 random events"),
    ("old_summit_px", F["v3"].loc[SETS[0], "B px"], "v3 station average: summit px share"),
    ("new_A_f1", v13.loc["qxn+amp+pick", "A_macro_f1"], "New model: test A macro F1"),
    ("old_A_f1", F["v3"].loc[SETS[0], "A_macro_f1"], "v3 station average: test A macro F1"),
    ("new_v3px_px", v13.loc["qxn+amp+pick", "B px | v3 px"], "Share of old-catalog summit px that the new model still calls px"),
    ("old_A_eq_su", F["v3"].loc[SETS[0], "A eq->su"], "v3 station average: analyst eq called su"),
    ("old_A_su_px", F["v3"].loc[SETS[0], "A su->px"], "v3 station average: analyst su called px"),
    ("new_A_su_px", v13.loc["qxn+amp+pick", "A su->px"], "New model: analyst su called px"),
    ("new_A_eq_su", v13.loc["qxn+amp+pick", "A eq->su"], "New model: analyst eq called su"),
    ("new_B_eq", v13.loc["qxn+amp+pick", "B eq"], "New model: summit events called eq (truth unknown)"),
    ("A_n", 748, "Test A events (PNSN 2021–22, analyst label)"),
    ("A_px_n", 72, "Test A px events"),
    ("A_weak_n", 27, "Test A events that are weak (≤3 stations ≥10 dB)"),
    ("B_n", 1000, "Test B random summit events (2021–22)"),
    ("train_px", int(trc.loc[("pnsn", "px")]), "Training px events"),
    ("train_eq", int(trc.loc[("pnsn", "eq")]), "Training eq events"),
    ("train_su", int(trc.xs("su", level="cls").sum()), "Training su events (PNSN + curated summit)"),
    ("far_weak_eq_su", round(float((far[far.strength == "Weak"].pred == "su").mean()), 3), "Weak eq beyond 22 km called su (CV)"),
    ("imp_pick", g.get("Pickers", 0), "Pickers' share of test A F1 (permutation)"),
    ("imp_qxn", g.get("QuakeXNet", 0), "QuakeXNet's share of test A F1 (permutation)"),
    ("imp_amp", g.get("Amplitude", 0), "Amplitude's share of test A F1 (permutation)"),
    ("px_n", len(p), "PNSN px events 2010–2022 (CV)"),
    ("px_to_su_new", px.query("strength == 'All' and model == 'new'").to_su.item(), "New model (CV): PNSN px called su"),
    ("px_to_su_old", px.query("strength == 'All' and model == 'old'").to_su.item(), "v3 station average: PNSN px called su"),
    ("px_to_eq_new", px.query("strength == 'All' and model == 'new'").to_eq.item(), "New model (CV): PNSN px called eq"),
    ("px_to_eq_old", px.query("strength == 'All' and model == 'old'").to_eq.item(), "v3 station average: PNSN px called eq"),
    ("px_in_train", int((p.split == "train").sum()), "PNSN px that were in the training split"),
    ("px_far", round(px_far, 3), "PNSN px more than 22 km from Rainier"),
    ("px_dmed", round(px_dmed), "Median distance of PNSN px (km)"),
    ("A_px_su_new", v13.loc["qxn+amp+pick", "A px->su"], "New model: test A px called su"),
    ("A_px_su_old", F["v3"].loc[SETS[0], "A px->su"], "v3 station average: test A px called su"),
    ("catalog_n", 1554691, "Catalog v2 events to relabel"),
    ("cost_days_now", 55, "Relabel with the current method (days)"),
    ("cost_days_stream_lo", 3, "Day-level streaming estimate, low end (days)"),
    ("cost_days_stream_hi", 5, "Day-level streaming estimate, high end (days)"),
]
pd.DataFrame(facts, columns=["key", "value", "meaning"]).to_csv(f"{OUT}/facts.csv", index=False)
print(open(f"{OUT}/facts.csv").read()); print(e); print(imp.sort_values("f1_drop", ascending=False).head(12)); print(g); print(px)
