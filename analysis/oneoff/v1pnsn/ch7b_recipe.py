import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch7_final_labels"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
PX, AMB, TINT = "#1baf7a", "#eda100", "#f4f3ee"
GC = {"q": "#7a5cc7", "a": "#c47a12", "p": "#2f8f8f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
COLS = ["q_eq_mean", "q_eq_vote", "q_px_mean", "q_px_vote", "q_su_mean", "q_su_vote", "q_eq_top3", "q_px_top3", "q_su_top3",
        "top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr", "n_sta"]
LAB = {"q_eq_mean": "mean p(earthquake)", "q_px_mean": "mean p(explosion)", "q_su_mean": "mean p(surface)", "q_eq_vote": "vote share earthquake",
       "q_px_vote": "vote share explosion", "q_su_vote": "vote share surface", "q_eq_top3": "p(earthquake), 3 loudest", "q_px_top3": "p(explosion), 3 loudest",
       "q_su_top3": "p(surface), 3 loudest", "top_d_summit": "distance to summit", "amp_decay": "amplitude decay", "amp_corr": "decay fit",
       "n_snr10": "stations > 10 dB", "n_det": "detecting stations", "nS": "S picks", "nE": "earthquake-onset flags", "nP": "surface-event onsets",
       "ps_share": "share with P and S", "sp_med": "median S − P", "p_slowness": "P moveout", "p_corr": "P moveout fit", "n_sta": "stations with data"}
grp = lambda c: "q" if c.startswith("q_") else ("p" if c in ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"] else "a")
X = pd.read_pickle("/data/wsd01/ak287/px_fix/px_table.pkl").reset_index(drop=True)
A = np.sort(pd.read_csv("/data/wsd01/ak287/validate/far_eq_arrivals.csv").arr.values)
i = np.searchsorted(A, X.ts.values - 90); far = np.zeros(len(X), bool)
for s in range(6):
    j = np.clip(i + s, 0, len(A) - 1); d = X.ts.values - A[j]; far |= (d >= -15) & (d <= 90)
night = (X.local_hour >= 20) | (X.local_hour <= 5)
y = np.where(X.pnsn, 1, np.where(night & ~far, 0, -1))
years = sorted(X.year.unique()); fold = X.year.map({yr: k % 5 for k, yr in enumerate(years)}).to_numpy()
oof = np.zeros(len(X)); rng = np.random.default_rng(0); drop = {c: [] for c in COLS}
for k in range(5):
    tr = (fold != k) & (y >= 0); te = (fold == k) & (y >= 0)
    w = 1 / pd.Series(y[tr]).map(pd.Series(y[tr]).value_counts()).to_numpy()
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0).fit(X.loc[tr, COLS], y[tr], sample_weight=w)
    oof[fold == k] = m.predict_proba(X.loc[fold == k, COLS])[:, 1]
    base = roc_auc_score(y[te], m.predict_proba(X.loc[te, COLS])[:, 1])
    for c in COLS:
        Z = X.loc[te, COLS].copy(); Z[c] = rng.permutation(Z[c].to_numpy()); drop[c].append(base - roc_auc_score(y[te], m.predict_proba(Z)[:, 1]))
lab = y >= 0; auc = roc_auc_score(y[lab], oof[lab]); imp = pd.Series({c: np.mean(v) for c, v in drop.items()}).sort_values(ascending=False)
npos, nneg, nun = int((y == 1).sum()), int((y == 0).sum()), int((y < 0).sum())
print(auc, npos, nneg, nun, imp.head(8).round(4).to_dict(), [[yr for yr in years if (k == years.index(yr) % 5)] for k in range(5)])
fold_years = [[yr for n, yr in enumerate(years) if n % 5 == k] for k in range(5)]

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "FINAL LABELS", fontsize=12, color=AMB, fontweight="bold", va="top")
fig.text(0.04, 0.918, "How the blast score is built", fontsize=22, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.858, "A second, small classifier that only looks inside the classifier's 'explosions'", fontsize=13.5, color=INK2, va="top")
def box(x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure, color=c, lw=0))
steps = [("1 · Inputs", "the same 21 event features + number of\nstations with data. No hour, weekday or\nyear: the clock is kept for checking."),
         ("2 · Teaching examples", f"yes, blast: {npos:,} matched to PNSN explosions\nno: {nneg:,} at night (20–06 h), not on a\ndistant-quake arrival. Other {nun:,}: scored only."),
         ("3 · Model", "boosted decision trees (300 trees, depth 4),\nyes and no weighted equally."),
         ("4 · Honest scores", f"years split into 5 groups; train on 4, score\nthe 5th. Every event is scored by a model\nthat never saw its year. AUC {auc:.2f}.")]
y0 = 0.8
for k, (t1, body) in enumerate(steps):
    h = 0.155; box(0.04, y0 - h, 0.47, h - 0.012, TINT)
    fig.text(0.055, y0 - 0.018, t1, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.055, y0 - 0.058, body, fontsize=12, color=INK2, va="top", linespacing=1.35)
    y0 -= h
a = fig.add_axes([0.73, 0.2, 0.24, 0.52]); top = imp.head(10)[::-1]
a.barh(range(len(top)), top.values, 0.66, color=[GC[grp(c)] for c in top.index])
a.set_yticks(range(len(top)), [LAB[c] for c in top.index], fontsize=11.5); a.tick_params(axis="x", labelsize=10.5)
for yy, v in enumerate(top.values): a.text(v + 0.0005, yy, f"{v:.3f}", va="center", fontsize=10, color=INK2)
a.set_xlabel("drop in AUC when shuffled", fontsize=11.5); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_xlim(0, top.max() * 1.3)
a.set_title("What it leans on (top 10)", loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=28)
for k, (g, nm) in enumerate((("q", "QuakeXNet"), ("a", "amplitude / stations"), ("p", "pickers"))): fig.text([0.57, 0.685, 0.865][k], 0.805, "■ " + nm, fontsize=11, color=GC[g], fontweight="bold")
fig.text(0.04, 0.11, "Output: a blast score from 0 to 1 for every classifier explosion; ≥ 0.9 and not a distant earthquake → 'explosion'.\nIt leans most on how many stations see the event: blasts are recorded widely, noise by a few.", fontsize=12.5, color=INK, va="top", linespacing=1.4)
foot = f"Year groups: {' | '.join(', '.join(str(y_) for y_ in g) for g in fold_years)}. Importance: shuffle one input in the held-out years. src/retrain/px_clean.py."
fig.text(0.04, 0.012, foot, fontsize=9, color=MUTED, va="bottom")
fig.savefig(f"{OUT}/4a_blast_recipe.png"); plt.close(fig)
