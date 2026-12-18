import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch14_lf"; RV = "/data/wsd01/ak287/summit_eq_review"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, EQ, LF, AMB, BAD, TINT = "#2a78d6", "#eb6834", "#8a5cc7", "#eda100", "#d03b3b", "#f4f3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOW-FREQUENCY EARTHQUAKES"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
E = pd.read_csv(f"{RV}/events.csv"); GN = {"eq_eq": ("earthquakes called eq", EQ), "eq_su_deep": ("PNSN eq called su, below sea level", "#b39ddb"), "eq_su_shallow": ("PNSN eq called su, above sea level", LF), "su_su": ("surface events", SU)}

# ---------- 1: depth ----------
rows = [("below sea level", 1313 + 1 + 45, 45), ("0–1.5 km above", 193 + 29, 29), ("> 1.5 km above\nsea level", 178 + 145, 145)]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Some summit earthquakes look like surface events", "PNSN earthquakes near the summit, 2010–22: share the classifier calls 'surface event', by PNSN depth")
a = fig.add_axes([0.07, 0.2, 0.45, 0.55]); x = np.arange(3); v = [r_[2] / r_[1] for r_ in rows]
a.bar(x, v, 0.6, color=[EQ, "#c08ab8", LF])
for xx, (lab, n, k) in zip(x, rows): a.text(xx, k / n + 0.015, f"{100 * k / n:.0f}%\n({k} of {n})", ha="center", fontsize=12)
a.set_xticks(x, [r_[0] for r_ in rows], fontsize=12); a.set_ylim(0, 0.6); a.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%")
a.set_ylabel("called surface event"); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("The shallower, the more 'surface event'", loc="left", fontsize=13, fontweight="bold", color=INK)
t = fig.add_axes([0.58, 0.2, 0.4, 0.55]); t.axis("off")
t.text(0, 1.0, "What we see", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "• Overall the classifier is right on 95%\n  of summit earthquakes (leave-one-\n  year-out), 91% on unseen 2021–22.\n\n• The misses are not random: almost\n  half of the earthquakes PNSN puts\n  in the cone above 1.5 km are called\n  surface events.\n\n• Are they mislabelled, or a third kind\n  of event between the two?", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Within 10 km of the summit; PNSN depth relative to sea level (summit at 4.4 km). /data/wsd01/ak287/event_net/summit_depth.txt, summit_eq_su.txt.")
fig.savefig(f"{OUT}/1_depth.png"); plt.close(fig)

# ---------- 2: look ----------
S = np.load(f"{RV}/spectra.npy", allow_pickle=True).item(); fr = np.fft.rfftfreq(2048, 1 / 100); k = (fr >= 0.8) & (fr <= 25)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "They are low-frequency", "Median spectrum of 20 events per group (vertical, near stations), and one example spectrogram each")
a = fig.add_axes([0.07, 0.17, 0.4, 0.6])
for g in ["eq_eq", "eq_su_shallow", "eq_su_deep", "su_su"]:
    m = np.median(S[g], 0)[k]; a.loglog(fr[k], m / m.max(), color=GN[g][1], lw=2.6 if g in ("eq_eq", "eq_su_shallow", "su_su") else 1.6, label=GN[g][0])
a.set_xlabel("frequency (Hz)"); a.set_ylabel("amplitude (scaled to peak)"); a.legend(frameon=False, fontsize=10.5, loc="lower left"); a.grid(color=GRID, which="both", lw=0.5)
a.set_title("Median spectra", loc="left", fontsize=13, fontweight="bold", color=INK)
ex = [("eq_eq", "earthquake (PNSN eq, called eq)"), ("eq_su_shallow", "shallow PNSN eq, called su"), ("su_su", "surface event (PNSN su)")]
for i, (g, ttl) in enumerate(ex):
    rid = E[(E.group == g) & E.has_fig].id.iloc[0]; im = Image.open(f"{RV}/fig/{rid}.png").convert("RGB"); W, H = im.size
    crop = im.crop((int(W * 0.625), int(H * 0.09), int(W * 0.975), int(H * 0.46)))
    ax = fig.add_axes([0.56, 0.55 - i * 0.215, 0.4, 0.175]); ax.imshow(crop); ax.axis("off")
    ax.set_title(ttl, loc="left", fontsize=11.5, color=GN[g][1], fontweight="bold", pad=3)
fig.text(0.56, 0.8, "Spectrograms 0–25 Hz, nearest summit station, −10 to 50 s", fontsize=11.5, color=INK2)
foot(fig, f"Frequency index (median): earthquakes {E[E.group == 'eq_eq'].FI.median():+.2f}, shallow eq called su {E[E.group == 'eq_su_shallow'].FI.median():+.2f}, surface events {E[E.group == 'su_su'].FI.median():+.2f}. src/retrain/summit_eq_review.py.")
fig.savefig(f"{OUT}/2_look.png"); plt.close(fig)

# ---------- 3: features ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch14_s3.py").read())

# ---------- 4: decision ----------
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "lf_pct", "n_snr10"]); l = c[c.lf_pct.notna()]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A score, not a new label", "No feature set separates them cleanly, so the catalog keeps 'surface event' and adds a ranking for review")
cards = [("Tried", BAD, "• picker probabilities, envelope\n  shape: no help\n• our own depth from P/S picks:\n  AUC 0.69\n• a dedicated LF classifier:\n  AUC 0.83, catches 44% of these\n  earthquakes at 5% of surface\n  events flagged"),
         ("Decided", SU, "• keep the 'surface event' label\n• add lf_pct (how earthquake-like\n  a summit surface event looks) to\n  well-recorded summit events\n  only (≥ 8 stations above 10 dB):\n  weak events score high just for\n  being small"),
         ("In the catalog", AMB, f"• {len(l):,} events scored\n• {(l.lf_pct >= 0.95).sum():,} at lf_pct ≥ 0.95:\n  a review list\n• a separate deep-event score\n  (p_deep, AUC 0.91) ranks\n  possible small deep earthquakes")]
for k_, (t1, col, body) in enumerate(cards):
    x0 = 0.04 + k_ * 0.315; box(fig, x0, 0.14, 0.29, 0.64, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "src/retrain/lf_score.py (/data/wsd01/ak287/lf/lf_all.csv), deep_score.py, summit_depth.py; final catalog column lf_pct.")
fig.savefig(f"{OUT}/4_decision.png"); plt.close(fig)

# ---------- 5: summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What we can say", "Low-frequency events near the summit")
cols3 = [("Found", SU, "• About 1 in 20 summit PNSN\n  earthquakes is called a surface\n  event; two thirds of those sit\n  > 1.5 km above sea level (PNSN)\n• They are low-frequency, with\n  S picks at ~5 stations and a\n  short S − P"),
         ("Open", AMB, "• Two readings fit: PNSN\n  mislabels near the summit, or\n  shallow low-frequency (glacier)\n  earthquakes, a class between\n  our two\n• The data so far cannot choose"),
         ("Next", BAD, "• Review the 1,196 top-ranked\n  events with an analyst\n• Check their season and place\n  against glacier activity\n• Consider a separate LF class")]
for k_, (t1, col, body) in enumerate(cols3):
    x0 = 0.04 + k_ * 0.315; box(fig, x0, 0.14, 0.29, 0.64, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Summit eq/su check, depth test, review page and LF score as on the earlier slides.")
fig.savefig(f"{OUT}/5_summary.png"); plt.close(fig)
print("ok")
