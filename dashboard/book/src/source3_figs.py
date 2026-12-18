"""Slide figures 25-30 of the book chapter 'Source features': what the clustering literature checks, and four checks of
whether the k = 4 source clusters are different sources (dashboard/book/figures/ch16_source/).

Data: dashboard/cluster_explainer/data/source2.json ("validity", from src/source/cluster_validity.py) and lit_clustering.py.
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source3_figs.py
"""
import os, json, textwrap
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from lit_clustering import LIT, VAL

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "ch16_source")
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "source2.json")))
V = D["validity"]
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, AMB, BAD, TINT, GOOD, GRAY, SRC = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#b9b8b0", "#d48a00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
SRCS = "Data: /data/wsd01/ak287/source/epoch/validity; figure data dashboard/cluster_explainer/data/source2.json."
K4 = D["cluster"]["all_ok_noimp"]["k"]["4"]["profile"]


def nm(c):
    p = K4[c]
    return "slow build-up, long" if p["rise_near"] >= 7 else ("short source, grows with distance" if p["dur0_24"] < 6 else ("long, peaks out of order" if p["pk_scatter_24"] >= 2.5 else "medium, tidy"))


def head(fig, t, s, eb="SOURCE FEATURES · ARE THE CLUSTERS REAL?"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, textwrap.fill(s, 112), fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, textwrap.fill(t, 170), fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def new(): return plt.figure(figsize=(12.8, 7.2), dpi=150)
def save(fig, name): fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)
def card(fig, x, y, w, h, title, body, width=30, col=INK2):
    box(fig, x, y, w, h, TINT)
    fig.text(x + 0.018, y + h - 0.03, title, fontsize=13, color=MUTED, va="top", fontweight="bold")
    fig.text(x + 0.018, y + h - 0.085, textwrap.fill(body, width), fontsize=13.5, color=col, va="top", linespacing=1.5)


# 25: how the literature checks its clusters
fig = new()
head(fig, "How 18 clustering studies checked their clusters", "Most checked clusters against time patterns or other sensors; few tested against 'no structure' or synthetic truth, "
     "and none had to split two similar source types with ~20 labelled episodes", eb="SOURCE FEATURES · LITERATURE")
a = fig.add_axes([0.2, 0.1, 0.48, 0.62]); rows = LIT + [("", "This chapter", "", "", "", "", "", "", "ours", {"labels", "time", "external", "synthetic", "stability", "null"})]
col = {"use": GOOD, "maybe": AMB, "skip": GRAY, "ours": BLUE}
for i, r in enumerate(rows):
    for j, (k, _) in enumerate(VAL):
        if k in r[9]:
            a.add_patch(plt.Rectangle((j + 0.08, i + 0.12), 0.84, 0.76, color=col[r[8]], lw=0))
a.set_xlim(0, len(VAL)); a.set_ylim(len(rows), 0); a.set_xticks(np.arange(len(VAL)) + 0.5, [textwrap.fill(v, 12) for _, v in VAL], fontsize=10.5)
a.xaxis.tick_top(); a.set_yticks(np.arange(len(rows)) + 0.5, [r[1] for r in rows], fontsize=10.5); a.tick_params(length=0); a.spines[:].set_visible(False)
for i, r in enumerate(rows[:-1]):
    if i == 0 or r[0] != rows[i - 1][0]:
        a.axhline(i, color=AX, lw=0.8)
fig.legend(handles=[Patch(color=GOOD, label="ideas we use"), Patch(color=AMB, label="partly useful"), Patch(color=GRAY, label="does not fit su events"), Patch(color=BLUE, label="this chapter")],
           frameon=False, fontsize=10.5, loc="lower left", bbox_to_anchor=(0.71, 0.08))
card(fig, 0.72, 0.3, 0.25, 0.5, "Four checks we took", "1  Test against one continuous cloud (gap statistic, Johnson, Jenkins).  2  Synthetic events with known truth (Unglert).  "
     "3  Infrasound, season, weather (Barkaoui, Holtzman).  4  Controls: noise (Sawi), station halves (Unglert), other methods (Soubestre, Duque).", 29)
foot(fig, "Studies grouped as deep/scattering, spectral (SpecUFEx, SOM), noise and volcano; full list with what each did in the book page. Review 30 Nov 2026 from full texts where open, abstracts or theses otherwise. "
     "dashboard/book/src/lit_clustering.py.")
save(fig, "25_lit.png")

# 26: discrete or continuous?
fig = new(); di = V["discrete"]["all"]; sy = V["synth"]
head(fig, "Check 1: is there a natural number of groups?", "The su have more shape than a Gaussian cloud with the same correlations, but it grows smoothly with k; "
     f"it never jumps at one k, as two true types do at k = 2 (silhouette at k = 4: {di['sil_k4']:.2f} vs {di['sil_k4_null']:.2f} for the cloud)")
a = fig.add_axes([0.09, 0.18, 0.36, 0.55]); ks = np.arange(1, 9)
for g, s_, c, lab in [(di["gap"], di["gap_sd"], SRC, "Rainier su"), (sy["two_types"]["metrics"]["gap"], sy["two_types"]["metrics"]["gap_sd"], GOOD, "synthetic: two types"),
                      (sy["continuum"]["metrics"]["gap"], sy["continuum"]["metrics"]["gap_sd"], GRAY, "synthetic: continuum")]:
    a.errorbar(ks, g, yerr=s_, color=c, lw=2.5, marker="o", ms=6, capsize=3, label=lab)
a.axhline(0, color=INK, lw=1); a.set_xlabel("number of clusters k"); a.set_ylabel("gap (structure beyond one cloud)", fontsize=12); a.legend(frameon=False, fontsize=11, loc="upper left")
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Gap statistic", fontsize=13, color=INK, loc="left")
a = fig.add_axes([0.53, 0.18, 0.2, 0.55]); items = [("Rainier su", di), ("synthetic\ntwo types", sy["two_types"]["metrics"]), ("synthetic\ncontinuum", sy["continuum"]["metrics"])]
y = np.arange(len(items)); w = 0.36
a.barh(y - w / 2, [m["sil_k4"] for _, m in items], w * 0.9, color=[SRC, GOOD, GRAY], label="data")
a.barh(y + w / 2, [m["sil_k4_null"] for _, m in items], w * 0.9, color="none", edgecolor=INK2, hatch="//", label="its matched cloud")
a.set_yticks(y, [n for n, _ in items], fontsize=11); a.invert_yaxis(); a.set_xlabel("silhouette at k = 4"); a.set_xlim(0, 0.24); a.legend(frameon=False, fontsize=10, loc="center right")
a.set_title("Cluster separation", fontsize=13, color=INK, loc="left")
card(fig, 0.77, 0.2, 0.2, 0.55, "Reading", f"Two real types give a jump at k = 2; the su give no jump at any k. Their cloud is lopsided (a mixture model is sure of {di['cert']['share_gt_090'] * 100:.0f}% of su "
     f"vs {di['cert_null']['share_gt_090'] * 100:.0f}% in the Gaussian cloud), more than our synthetic continuum, but not split into a few groups.", 21)
foot(fig, f"8 source features, quantile-normal; 6,000 su drawn at random; null = Gaussian with the same mean and covariance; gap statistic (Tibshirani 2001), 10 null draws, KMeans. "
     "Same shape with complete cases and de-quantised rise time. Tibshirani's rule gives k = 1 for the su because of the dip at k = 2. GMM BIC chooses 7-8 components for the su and for the synthetic continuum alike, so it cannot tell. "
     "src/source/cluster_validity.py discrete, synth. " + SRCS)
save(fig, "26_discrete.png")

# 27: synthetic truth
fig = new(); tt = sy["two_types"]; ex = V["synth_examples"]
head(fig, "Check 2: synthetic events with known truth", "Impact trains, smooth flows and mixes, sent through the real station geometry, site terms, path model and noise, "
     "then through the same features and clustering")
a = fig.add_axes([0.07, 0.5, 0.36, 0.26]); t = np.arange(len(ex["1.0"])) / 5.0
for k, c, lab in [("1.0", SRC, "impact train (α = 1)"), ("0.5", BLUE, "mix (α = 0.5)"), ("0.0", GRAY, "smooth flow (α = 0)")]:
    a.plot(t, np.array(ex[k]) + {"1.0": 2.2, "0.5": 1.1, "0.0": 0}[k], color=c, lw=1.8, label=lab)
a.set_yticks([]); a.set_xlabel("seconds at the source"); a.legend(frameon=False, fontsize=10.5, loc="upper right"); a.spines["left"].set_visible(False)
a.set_title("Source envelopes (examples)", fontsize=13, color=INK, loc="left"); a.set_xlim(0, 100)
a = fig.add_axes([0.2, 0.17, 0.23, 0.22]); rh = tt["rho_alpha"]; fs = ["dur0_24", "rise_near", "site_left_24", "pk_scatter_24", "dur_slope_24", "impacts_near"]
PL = {"dur0_24": "duration at source", "rise_near": "rise time", "site_left_24": "station leftover", "pk_scatter_24": "peak-time scatter", "dur_slope_24": "duration growth", "impacts_near": "impacts"}
a.barh(range(len(fs)), [abs(rh[f]) for f in fs], color=BLUE, height=0.6); a.set_yticks(range(len(fs)), [PL[f] for f in fs], fontsize=10.5); a.invert_yaxis()
a.set_xlim(0, 1); a.set_xlabel("|ρ| with α (two types)", fontsize=11); a.set_title("Which features see the type", fontsize=12, color=INK, loc="left")
a = fig.add_axes([0.53, 0.2, 0.2, 0.55]); ab = tt["alpha_by_cluster"]
for i, c in enumerate(sorted(ab, key=lambda c: ab[c][1])):
    lo, md, hi = ab[c]; a.plot([lo, hi], [i, i], color=GRAY, lw=4, solid_capstyle="round"); a.plot(md, i, "o", color=GOOD, ms=11)
a.set_yticks(range(len(ab)), [f"cluster {i + 1}" for i in range(len(ab))]); a.set_xlim(-0.05, 1.05); a.set_xlabel("α of its events (10–90%)")
a.set_title("Two types: clusters\nrecover them", fontsize=13, color=INK, loc="left")
card(fig, 0.77, 0.2, 0.2, 0.55, "So", f"Features and clustering can separate impact trains from flows when the two exist. For the continuum, k = 4 clusters are still fairly stable "
     f"(refit agreement {sy['continuum']['metrics']['ari_k4']:.2f}, {sy['continuum']['metrics']['ari_k4_null']:.2f} for a plain cloud): stable is not the same as separate.", 21)
foot(fig, f"{tt['n']:,} two-type and {sy['continuum']['n']:,} continuum events; geometry, site terms and noise levels copied from random real su; source spectra drawn continuously. "
     "Synthetic events are cleaner than real ones (station leftover ~0.06 vs 0.25 log units), so this is a best case. src/source/cluster_validity.py synth. " + SRCS)
save(fig, "27_synth.png")

# 28: external
fig = new(); ex = V["external"]; inf = ex["infra"]; slow = str(ex["slow"])
head(fig, "Check 3: do other sensors and the weather see the clusters?", "Infrasound does: the two longer-building clusters are heard in the air more often, the icequake-like cluster rarely. "
     "Weather barely does: within the same month, clusters differ little in temperature, rain, snow or wind")
a = fig.add_axes([0.13, 0.2, 0.2, 0.55]); cs = sorted(inf, key=lambda c: -inf[c]["share"])
a.barh(range(len(cs)), [inf[c]["share"] * 100 for c in cs], color=[SRC if inf[c]["share"] > ex["infra_base"] else GRAY for c in cs], height=0.6); a.invert_yaxis()
for i, c in enumerate(cs):
    a.text(inf[c]["share"] * 100 + 0.8, i, f"p {inf[c]['p']:.3f}" if inf[c]["p"] >= 0.001 else "p < 0.001", va="center", fontsize=10.5, color=INK2)
a.set_yticks(range(len(cs)), [textwrap.fill(nm(c), 16) for c in cs], fontsize=10.5); a.axvline(ex["infra_base"] * 100, color=INK, lw=1, ls="--")
a.set_xlabel("% heard by infrasound"); a.set_xlim(0, 45); a.set_title("Infrasound", fontsize=13, color=INK, loc="left")
a = fig.add_axes([0.43, 0.2, 0.27, 0.55]); mo = ex["month"]
for c, col_ in zip(sorted(K4, key=lambda c: -K4[c]["rise_near"]), [SRC, BLUE, GRAY, INK2]):
    sh = np.array(mo[c]["share"]) * 100
    a.fill_between(range(1, 13), np.array(mo[c]["lo"]) * 100, np.array(mo[c]["hi"]) * 100, color=col_, alpha=0.15, lw=0); a.plot(range(1, 13), sh, color=col_, lw=2.2, label=nm(c))
a.set_xticks(range(1, 13), list("JFMAMJJASOND")); a.set_ylabel("% of su that month"); a.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); a.set_ylim(10, 58)
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Share by month (95% over years)", fontsize=13, color=INK, loc="left")
a = fig.add_axes([0.81, 0.2, 0.16, 0.55]); wv = ["temp24", "rain24", "snow24", "gust24"]; WL = ["temp.", "rain", "snow", "gust"]; cl = sorted(K4, key=lambda c: -K4[c]["rise_near"])
M = np.array([[ex["weather"][c][v]["auc"] for v in wv] for c in cl])
a.imshow(M, cmap="RdBu_r", vmin=0.4, vmax=0.6, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]): a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=11)
SH = {"slow build-up, long": "slow", "medium, tidy": "medium", "short source, grows with distance": "short", "long, peaks out of order": "out of\norder"}
a.set_xticks(range(len(wv)), WL, fontsize=10.5); a.set_yticks(range(len(cl)), [SH[nm(c)] for c in cl], fontsize=10); a.tick_params(length=0)
a.set_title("Weather, 24 h before\n(AUC vs other clusters)", fontsize=12, color=INK, loc="left")
foot(fig, f"Infrasound: 766 su since Jul 2020 (infra_check), binomial test against the overall share {ex['infra_base'] * 100:.0f}% (dashed). Months in local time; CI from resampling years. "
     "Weather: ERA5 at the summit grid point, AUC of one cluster vs the others within the same calendar month (0.5 = no difference); differences of ±0.02 are 'significant' only because n is large. "
     "src/source/cluster_validity.py external. " + SRCS)
save(fig, "28_external.png")

# 29: controls
fig = new(); co = V["controls"]; nz = co["noise"]; sb = co["subsets"]; me = co["method"]
head(fig, "Check 4: controls", "Noise does not make the clusters. But the multi-station shape features are not repeatable from half the stations, "
     "and other reasonable methods draw the borders elsewhere; only the falls-and-flows end stays put")
a = fig.add_axes([0.07, 0.22, 0.17, 0.5])
a.bar([0, 1, 2], [nz["from_noise"], nz["from_path"], nz["from_features"]], color=[GOOD, AMB, GRAY], width=0.6); a.axhline(0.25, color=INK, lw=1, ls="--")
a.set_xticks([0, 1, 2], ["pre-event\nnoise", "SNR,\ndistance", "the features\n(check)"], fontsize=10.5); a.set_ylim(0, 1.05); a.set_ylabel("balanced accuracy (chance 0.25)")
a.set_title("Predict the cluster from …", fontsize=12, color=INK, loc="left")
a = fig.add_axes([0.43, 0.22, 0.2, 0.5]); rh = sb["odd_even"]["rho"]; rn = sb["near_far"]["rho"]; ff = sorted(rh, key=lambda f: -rh[f])
PL2 = {"src_24_12": "slope 1–2 → 2–4 Hz", "src_48_24": "slope 2–4 → 4–8 Hz", "dur0_24": "duration at source", "dur_slope_24": "duration growth", "pk_slope_24": "peak delay / km",
       "pk_scatter_24": "peak-time scatter", "site_left_24": "station leftover", "rise_near": "rise time (nearest)"}
y = np.arange(len(ff)); w = 0.38
a.barh(y - w / 2, [rh[f] for f in ff], w * 0.9, color=BLUE, label="odd vs even stations"); a.barh(y + w / 2, [rn[f] for f in ff], w * 0.9, color=SRC, label="near vs far half")
a.set_yticks(y, [PL2[f] for f in ff], fontsize=10.5); a.invert_yaxis(); a.set_xlim(0, 1); a.set_xlabel("Spearman ρ between the two halves"); a.legend(frameon=False, fontsize=10, loc="lower right")
a.set_title("Same event, half the stations", fontsize=12, color=INK, loc="left")
a = fig.add_axes([0.77, 0.22, 0.2, 0.5]); mk = ["complete", "ward", "no_path_site", "gmm", "zscore"]; ML = {"complete": "complete cases", "ward": "Ward", "no_path_site": "no path/site fix", "gmm": "Gaussian mixture", "zscore": "z-score scaling"}
mm_ = lambda r: np.mean([r[k] for k in ["rockfall", "snow avalanche", "ice fall", "debris flow"]])
a.barh(np.arange(len(mk)) - 0.2, [me[k]["ari"] for k in mk], 0.36, color=GRAY, label="agreement with main (ARI)")
a.barh(np.arange(len(mk)) + 0.2, [mm_(me[k]["refs"]) - np.mean([me[k]["refs"]["icequake"], me[k]["refs"]["summit LF"]]) for k in mk], 0.36, color=SRC, label="falls/flows minus icequake/LF\nshare in its slow cluster")
a.set_yticks(range(len(mk)), [ML[k] for k in mk], fontsize=10.5); a.invert_yaxis(); a.set_xlim(0, 1); a.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(-0.4, -0.06))
a.set_title("Other methods", fontsize=12, color=INK, loc="left")
foot(fig, f"Noise: per-band pre-event noise level and slopes, logistic regression, 5-fold. Halves: stations ranked by distance per event, features recomputed from each half (≥ 3 stations), "
     f"{sb['odd_even']['n']:,} and {sb['near_far']['n']:,} events; cluster agreement odd/even {sb['odd_even']['agree'] * 100:.0f}%, near/far {sb['near_far']['agree'] * 100:.0f}%. "
     "Main = KMeans k = 4 on quantile-normal features, NaN as median. src/source/cluster_validity.py controls. " + SRCS)
save(fig, "29_controls.png")

# 30: summary
fig = new()
head(fig, "So, are the clusters different sources?", "Partly: one direction is real, the four boxes are not", eb="SOURCE FEATURES · SUMMARY")
items = [("Real", GOOD, "A direction from impulsive and short to slow-building and long. Mass-movement references sit at the slow end, icequakes and summit LF at the other, infrasound agrees, "
          "and every method keeps that order. Noise does not make it."),
         ("Not real", BAD, "Four separate source types. No natural number of groups (synthetic two-type data show one), borders move with the method, and with half the stations most "
          "multi-station shape numbers do not repeat."),
         ("So", BLUE, "Report a continuous falls-and-flows score with its uncertainty instead of hard clusters. Make the multi-station features steadier (more stations, fits that "
          "use the whole envelope) before sorting further, and spend effort on labels for rockfall vs avalanche.")]
for k, (t1, col_, body) in enumerate(items):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.2, 0.29, 0.58, TINT)
    fig.text(x0 + 0.018, 0.74, t1, fontsize=19, fontweight="bold", color=col_, va="top"); fig.text(x0 + 0.018, 0.65, textwrap.fill(body, 30), fontsize=14.5, color=INK2, va="top", linespacing=1.55)
foot(fig, "Code: src/source/cluster_validity.py (discrete, synth, external, controls). Outputs /data/wsd01/ak287/source/epoch/validity.")
save(fig, "30_summary.png")
