"""Report for px_diag.py: which physical features separate training px from su, and where the summit detections
the model called px (day and night) sit on them.

python src/retrain/px_diag_report.py /data/wsd01/ak287/px_diag [summit_feats.csv]
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from su_features import FEATURE_NAMES

RAINIER = {"RCM", "RCS", "STAR", "OBSR", "PR04", "PR05", "PARA", "LON", "LO2", "GTWY", "SIFT", "CRBN", "FMW", "RER"}
D = sys.argv[1]
t = pd.read_csv(os.path.join(D, "train_feats.csv"))
s = pd.read_csv(os.path.join(D, sys.argv[2] if len(sys.argv) > 2 else "summit_feats.csv"))
F = [f for f in FEATURE_NAMES if t[f].notna().mean() > 0.8]

night = lambda h: (h < 6) | (h >= 20)
groups = {
    "train px": t[t.cls == "px"],
    "train su": t[t.cls == "su"],
    "train su Rainier": t[(t.cls == "su") & t.station_code.isin(RAINIER)],
    "summit su": s[s.cls == "su"],
    "summit px day": s[(s.cls == "px") & ~night(s.local_hour)],
    "summit px night": s[(s.cls == "px") & night(s.local_hour)],
}
print("n:", {k: len(v) for k, v in groups.items()})
print("night share: train px %.2f, summit px %.2f, summit su %.2f" % (
    night(groups["train px"].local_hour).mean(), night(s[s.cls == "px"].local_hour).mean(),
    night(s[s.cls == "su"].local_hour).mean()))

# 1. single-feature separation, training px vs su (AUC, 0.5 = none), and the medians of every group
tp, ts = groups["train px"], groups["train su"]
rows = []
for f in F + ["snr_db"]:
    a, b = tp[f].dropna(), ts[f].dropna()
    auc = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    rows.append(dict(feature=f, auc_px_vs_su=round(max(auc, 1 - auc), 3), px_higher=auc > 0.5,
                     **{k: round(v[f].median(), 2) for k, v in groups.items()}))
r = pd.DataFrame(rows).sort_values("auc_px_vs_su", ascending=False)
pd.set_option("display.width", 250)
print("\n1. feature medians (sorted by how well the feature alone splits training px from su)")
print(r.to_string(index=False))

# 2. a physical px-vs-su classifier trained on the training features, applied to the summit detections.
# snr_db is left out on purpose: it is a recording condition, not a source property.
X, y = pd.concat([tp, ts])[F], np.r_[np.ones(len(tp)), np.zeros(len(ts))]
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)
p_cv = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
print("\n2. physical classifier (Z features only), 5-fold AUC on training px vs su: %.3f" % roc_auc_score(y, p_cv))
clf.fit(X, y)
for k in ["train su Rainier", "summit su", "summit px day", "summit px night"]:
    g = groups[k]
    p = clf.predict_proba(g[F])[:, 1]
    print(f"  {k:18s} n={len(g):5d}  physically px-like (p>0.5): {np.mean(p > 0.5):.2f}   median p {np.median(p):.2f}")

# 3. the same at matched SNR: does the summit px/su difference survive once SNR is equal?
print("\n3. summit: share the physical classifier calls px, by SNR bin (model's own call in columns)")
s["p_phys"] = clf.predict_proba(s[F])[:, 1]
s["snr_bin"] = pd.cut(s.snr_db, [-np.inf, 10, 15, 20, 30, np.inf])
print(s.groupby(["snr_bin", "cls"]).p_phys.agg(lambda v: round((v > 0.5).mean(), 2)).unstack().to_string())
print(s.groupby(["snr_bin", "cls"]).size().unstack().to_string())
t["snr_bin"] = pd.cut(t.snr_db, [-np.inf, 10, 15, 20, 30, np.inf])
print("\ntraining SNR bins (count):")
print(t.groupby(["snr_bin", "cls"]).size().unstack().to_string())
