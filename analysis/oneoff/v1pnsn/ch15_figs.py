import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch15_clustering"; F = f"{R0}/data/su_features"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, TINT, GOOD, CA, CB = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#2a78d6", "#d9822b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="CLUSTERING SURFACE EVENTS"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def cards(fig, items, y0=0.14, h=0.64):
    for k, (t1, col, body) in enumerate(items):
        x0 = 0.04 + k * 0.315; box(fig, x0, y0, 0.29, h, TINT)
        fig.patches.append(FancyBboxPatch((x0, y0 + h - 0.015), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
        fig.text(x0 + 0.018, y0 + h - 0.04, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, y0 + h - 0.11, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)

# ---------- 1: embedding ----------
E = np.load(f"{R0}/data/su_clustering_output/su_embeddings.npz")["embeddings"]; X = E - E.mean(0)
ev = np.linalg.svd(X, compute_uv=False) ** 2; ev = ev / ev.sum(); pr = 1 / np.sum(ev ** 2)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "First try: cluster QuakeXNet's own features", f"The 128 numbers QuakeXNet computes inside, for {len(E):,} surface events")
a = fig.add_axes([0.07, 0.2, 0.4, 0.55]); k = np.arange(1, 21)
a.bar(k, ev[:20], 0.7, color=SU); a.plot(k, np.cumsum(ev[:20]), color=INK, lw=2.2, marker="o", ms=4, label="cumulative")
a.axhline(0.9, color=MUTED, lw=1, ls=(0, (4, 3))); a.text(20, 0.92, "90%", fontsize=10.5, color=MUTED, ha="right")
a.set_xlabel("principal component"); a.set_ylabel("share of variance"); a.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); a.legend(frameon=False, fontsize=11.5, loc="center right")
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title(f"128 numbers, effectively {pr:.1f} dimensions", loc="left", fontsize=13, fontweight="bold", color=INK)
t = fig.add_axes([0.55, 0.2, 0.43, 0.55]); t.axis("off")
t.text(0, 1.0, "Why it failed", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "• QuakeXNet was trained to tell classes\n  apart, so inside one class its features\n  collapse to a few directions.\n\n• The second direction is mostly the\n  model's confidence (ρ = 0.70), not the\n  source.\n\n• Clusters do not survive resampling\n  (stability 0.37 at every k), and the only\n  thing that separates them strongly is\n  how many stations saw the event.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "data/su_clustering_output/su_embeddings.npz; notebooks/su_hierarchical_clustering.ipynb. Ward clustering on 10 principal components, bootstrap ARI.")
fig.savefig(f"{OUT}/1_embedding.png"); plt.close(fig)

# ---------- 2: physical features ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Second try: physical features from the waveform", "21 measurements in the spirit of Allstadt & Malone (2014): envelope shape, spectrum, how the frequency changes")
a = fig.add_axes([0.07, 0.22, 0.4, 0.52]); x = np.arange(2); w = 0.36
a.bar(x - w / 2, [0.0092, 0.0442], w, color=[MUTED, SU], label="waveform similarity")
a.bar(x + w / 2, [0.0124, 0.0375], w, color=["#c9c8c1", "#7fb0ea"], label="envelope similarity")
for xx, v in zip([-w / 2, w / 2, 1 - w / 2, 1 + w / 2], [0.0092, 0.0124, 0.0442, 0.0375]): a.text(xx, v + 0.001, f"+{v:.3f}", ha="center", fontsize=11.5)
a.set_xticks(x, ["QuakeXNet features", "physical features"]); a.set_ylabel("similarity gain inside clusters"); a.legend(frameon=False, fontsize=11, loc="upper left")
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Same 879 events, 6 clusters each", loc="left", fontsize=13, fontweight="bold", color=INK)
t = fig.add_axes([0.55, 0.2, 0.43, 0.55]); t.axis("off")
t.text(0, 1.0, "The test", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "Events in the same cluster should look\nalike. Measure the cross-correlation of\npairs inside vs across clusters, against\n1,000 random relabellings.\n\n• Physical features: about 5× the gain\n  of QuakeXNet's features (both beat\n  chance).\n• The effect is moderate: 0.23 vs 0.18\n  correlation; repeating icequakes reach\n  0.8.\n• Station-count features were removed:\n  they leaked detectability.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "src/su_features.py, su_crosscorr.py; 150,000 pairs. Similarity gain = mean CC inside clusters − across clusters.")
fig.savefig(f"{OUT}/2_features.png"); plt.close(fig)

# ---------- 3: k sweep ----------
K = pd.read_csv(f"{F}/k_sweep/k_sweep.csv")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How many groups? Two", f"{K.min_cluster.iloc[0] + K.max_cluster.iloc[0]:,} surface events, physical features, k = 2 to 12, three independent scores")
for j, (col, nm) in enumerate((("cc_waveform_sep", "similarity gain"), ("silhouette", "silhouette (compactness)"), ("stability_ari", "stability under resampling"))):
    a = fig.add_axes([0.07 + j * 0.31, 0.24, 0.25, 0.5]); a.plot(K.k, K[col], color=SU, lw=2.4, marker="o")
    a.scatter([2], [K[col].iloc[0]], s=160, color=BAD, zorder=3); a.set_xticks(range(2, 13, 2)); a.set_xlabel("number of clusters k")
    a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title(nm, loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.13, "k = 2 is best on all three at once (gain 0.088, silhouette 0.36, stability 0.74); k = 3–12 form a flat plateau.\n"
         "The six clusters used before were never special.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "data/su_features/k_sweep/k_sweep.csv (src/su_sweep_k.py).")
fig.savefig(f"{OUT}/3_k.png"); plt.close(fig)

# ---------- 4: the two groups ----------
fp = pd.read_csv(f"{F}/k2_profile/feature_profile.csv"); mp = pd.read_csv(f"{F}/k2_profile/month_profile.csv")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The two groups: low- and high-frequency", "2,435 low-frequency (A) and 436 high-frequency (B) surface events")
a = fig.add_axes([0.19, 0.22, 0.3, 0.52]); top = fp.head(5)[::-1]
y = np.arange(len(top))
a.barh(y - 0.18, top.A_median, 0.34, color=CA, label="A, low-frequency"); a.barh(y + 0.18, top.B_median, 0.34, color=CB, label="B, high-frequency")
NMF = {"spec_rolloff85_hz": "85% roll-off (Hz)", "spec_centroid_hz": "spectral centroid (Hz)", "band_ratio_10_20": "10–20 Hz energy share", "freq_index": "frequency index", "peak_freq_hz": "peak frequency (Hz)"}
a.set_yticks(y, [NMF.get(f_, f_) for f_ in top.feature], fontsize=11)
a.legend(frameon=False, fontsize=11, loc="lower right"); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_title("Top separating features (medians)", loc="left", fontsize=13, fontweight="bold", color=INK)
b = fig.add_axes([0.55, 0.22, 0.4, 0.52]); m = np.arange(1, 13)
b.plot(m, mp.A_pct, color=CA, lw=2.4, marker="o", label="A"); b.plot(m, mp.B_pct, color=CB, lw=2.4, marker="o", label="B")
b.set_xticks(m, list("JFMAMJJASOND")); b.set_ylabel("share of the group (%)"); b.legend(frameon=False, fontsize=11.5); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Month", loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.13, "A purely spectral split: duration and envelope shape barely differ. Not distance (same distance from the summit) and not station count.\n"
         "B peaks in late summer (Jul–Sep 32% vs 23%, p = 0.001), but 17% of B are single-spike glitches: screen them before reading B as a source.", fontsize=12, color=INK, va="top", linespacing=1.45)
foot(fig, "data/su_features/k2_profile, k2_context (src/su_describe_k2.py, su_k2_context.py). Station mix changes the B share (0–65%) but the split holds within every station.")
fig.savefig(f"{OUT}/4_groups.png"); plt.close(fig)

# ---------- 5: from clusters to types ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "From clusters to named types", "PNSN and CVO want rock falls, ice falls, avalanches, debris flows. ~600 catalogued events, held-out episodes")
a = fig.add_axes([0.25, 0.22, 0.3, 0.52])
rows = [("debris flow vs avalanche\n(St Helens)", 1.0, GOOD), ("rock fall vs avalanche\n(Rainier, held-out episodes)", 0.685, AMB), ("avalanche, per-class\n(held-out episodes)", 0.75, AMB), ("debris flow, per-class\n(held-out episodes)", 0.57, BAD)]
y = np.arange(len(rows))[::-1]; a.barh(y, [r_[1] for r_ in rows], 0.6, color=[r_[2] for r_ in rows])
for yy, r_ in zip(y, rows): a.text(r_[1] + 0.01, yy, "0.67–0.70" if r_[1] == 0.685 else f"{r_[1]:.2f}", va="center", fontsize=12)
a.axvline(0.5, color=INK2, lw=1, ls=(0, (4, 3))); a.text(0.505, len(rows) - 0.45, "chance", fontsize=10, color=INK2)
a.set_yticks(y, [r_[0] for r_ in rows], fontsize=11); a.set_xlim(0.4, 1.12); a.set_xlabel("balanced accuracy / score"); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
t = fig.add_axes([0.6, 0.2, 0.38, 0.56]); t.axis("off")
t.text(0, 1.0, "Hard checks", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "• Blind test on 29 timed events from\n  the park's geologic event database:\n  avalanches 4/5, debris flows 8/15,\n  rock falls 0/4, ice falls 0/5.\n\n• Faded to catalog size (≈ 18 dB) the\n  rock-fall vs avalanche split holds;\n  at 12 dB it fails.\n\n• On the catalog, most 'avalanche'\n  calls are false (only ~44% real).", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "src/subtype (feasibility.py, mora_check.py, aval_false_alarm.py); claims C70–C78, C81. Random splits inflated scores; episode-held-out CV used throughout.")
fig.savefig(f"{OUT}/5_types.png"); plt.close(fig)

# ---------- 6: infrasound ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Infrasound finds rock and ice falls", "Rule: sound arrives within 10 s of the expected acoustic time at ≥ 3 infrasound arrays (CC arrays, from July 2020)")
a = fig.add_axes([0.21, 0.22, 0.3, 0.52]); grp = [("rock & ice falls", 11, 18, "#8a5a2b"), ("icequakes & summit LF", 12, 280, MUTED), ("snow avalanches", 0, 1, "#9db9e0"), ("debris flows", 0, 1, AMB)]
y = np.arange(len(grp))[::-1]; v = [g_[1] / g_[2] for g_ in grp]; a.barh(y, v, 0.6, color=[g_[3] for g_ in grp])
for yy, g_ in zip(y, grp): a.text(g_[1] / g_[2] + 0.01, yy, f"{g_[1]} of {g_[2]}" if g_[2] > 1 else "never fires", va="center", fontsize=12)
a.set_yticks(y, [g_[0] for g_ in grp], fontsize=11.5); a.set_xlim(0, 0.8); a.xaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); a.set_xlabel("events where the rule fires")
a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_title("Known events", loc="left", fontsize=13, fontweight="bold", color=INK)
b = fig.add_axes([0.6, 0.22, 0.35, 0.52]); mb = ["M 0–0.5", "M 0.5–1", "M ≥ 1"]; sh = [0.06, 0.10, 0.20]
b.bar(range(3), sh, 0.6, color="#8a5a2b"); [b.text(i, s_ + 0.005, f"~{100 * s_:.0f}%", ha="center", fontsize=12) for i, s_ in enumerate(sh)]
b.set_xticks(range(3), mb); b.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); b.set_ylim(0, 0.26); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Catalog surface events: rock/ice-fall share", loc="left", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.04, 0.12, "Where seismic features fail, sound succeeds: rock and ice falls are loud in the air, icequakes are not. On 2,245 sampled catalog\n"
         "surface events since 2020, about 20% of those above M 1 are rock or ice falls; below M 0 it cannot be measured (shares are lower bounds).", fontsize=12, color=INK, va="top", linespacing=1.45)
foot(fig, "src/subtype/infrasound.py, catalog_infra.py; claims C79, C80. Rule settings were chosen on the same 18 rock/ice falls.")
fig.savefig(f"{OUT}/6_infrasound.png"); plt.close(fig)

# ---------- 7: summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What clustering can and cannot do", "Inside the 'surface event' class")
cards(fig, [("Works", GOOD, "• Physical waveform features, not\n  the classifier's own features\n• A robust split into low- and\n  high-frequency surface events;\n  the high-frequency group peaks\n  in late summer\n• Infrasound flags rock and ice\n  falls (~20% above M 1)"),
            ("Partly", AMB, "• Avalanche vs rock fall from the\n  waveform: ~0.7 on held-out\n  episodes, fails on small events\n• Debris flows: clear at St Helens,\n  weak at Rainier"),
            ("Does not (yet)", BAD, "• Rock fall and ice fall from\n  seismic data alone (0/9 blind)\n• The catalog 'avalanche' label:\n  mostly false, needs a second\n  check\n• Types for events below M 0")])
foot(fig, "Claims C70–C81; src/su_features.py, src/subtype; dashboard 'Rainier Surface Event Types' RXnbigfRy42i4GLpxZAz4W.")
fig.savefig(f"{OUT}/7_summary.png"); plt.close(fig)
print("ok", round(pr, 2))
