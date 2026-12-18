import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from event_net import event_feats
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch6_event_level"; EN = "/data/wsd01/ak287/event_net"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; V3, AMB, BAD, TINT = "#9a9993", "#eda100", "#d03b3b", "#f4f3ee"
GC = {"QuakeXNet": "#7a5cc7", "Amplitude": "#c47a12", "Pickers": "#2f8f8f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="THE LABELLING MODEL"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, color, lw=0, ec=None):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, fc=color, ec=ec or color, lw=lw))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2, color=INK2))

# ---------- fit + importance ----------
f = event_feats(EN, "v13")
Q = [c for c in f if c.startswith("q_")]; PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]; AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
CL = ["eq", "px", "su"]; tr = f[f.split == "train"]; A = f[(f.split == "test") & (f.source == "pnsn")]
y = tr.cls.map(CL.index).to_numpy(); w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(); ya = A.cls.map(CL.index).to_numpy()
cols = Q + AMP + PICK
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=w)
base = f1_score(ya, clf.predict(A[cols]), average="macro"); rng = np.random.default_rng(0); imp = {}
for c in cols:
    d = []
    for _ in range(20):
        X = A[cols].copy(); X[c] = rng.permutation(X[c].to_numpy()); d.append(base - f1_score(ya, clf.predict(X), average="macro"))
    imp[c] = np.mean(d)
grp = {c: "QuakeXNet" for c in Q} | {c: "Amplitude" for c in AMP} | {c: "Pickers" for c in PICK}
LAB = {"q_eq_mean": "mean p(earthquake)", "q_px_mean": "mean p(explosion)", "q_su_mean": "mean p(surface)", "q_eq_vote": "vote share earthquake",
       "q_px_vote": "vote share explosion", "q_su_vote": "vote share surface", "q_eq_top3": "p(earthquake), 3 loudest", "q_px_top3": "p(explosion), 3 loudest",
       "q_su_top3": "p(surface), 3 loudest", "top_d_summit": "loudest stations' distance to summit", "amp_decay": "amplitude decay with distance",
       "amp_corr": "how well amplitude decays", "n_snr10": "stations above 10 dB", "n_det": "stations that detect it", "nS": "stations with an S pick",
       "nE": "stations flagging an earthquake onset", "nP": "stations with a surface-event onset", "ps_share": "share with both P and S",
       "sp_med": "median S − P time", "p_slowness": "P moveout across the network", "p_corr": "how straight the P moveout is"}

# ---------- 8: overview ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The labelling model: two stages", "Stage 1 labels each station's recording; stage 2 looks at all stations together and gives one label per event")
box(fig, 0.04, 0.5, 0.2, 0.28, TINT); fig.text(0.055, 0.755, "Waveforms", fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.055, 0.7, "every station within\n22 km of the summit\n(up to 30), 3 components,\nground velocity", fontsize=12, color=INK2, va="top", linespacing=1.4)
box(fig, 0.3, 0.6, 0.27, 0.18, "#efeafa"); fig.text(0.315, 0.755, "Stage 1 · QuakeXNet v13", fontsize=15, fontweight="bold", color=GC["QuakeXNet"], va="top")
fig.text(0.315, 0.705, "a neural network, one station at a time:\n100 s spectrogram → p(eq, px, su, noise)", fontsize=12, color=INK2, va="top", linespacing=1.4)
box(fig, 0.3, 0.38, 0.27, 0.18, "#e6f3f3"); fig.text(0.315, 0.535, "Phase pickers", fontsize=15, fontweight="bold", color=GC["Pickers"], va="top")
fig.text(0.315, 0.485, "PhaseNet (two weight sets): P, S picks;\na4 (surface-event picker): onsets, and\nflags onsets that look like earthquakes", fontsize=12, color=INK2, va="top", linespacing=1.4)
box(fig, 0.3, 0.16, 0.27, 0.18, "#f8efe1"); fig.text(0.315, 0.315, "Amplitudes", fontsize=15, fontweight="bold", color=GC["Amplitude"], va="top")
fig.text(0.315, 0.265, "peak ground velocity (1–20 Hz)\nand SNR at every station", fontsize=12, color=INK2, va="top", linespacing=1.4)
box(fig, 0.63, 0.16, 0.16, 0.62, "#f1f1ee"); fig.text(0.645, 0.755, "21 numbers\nper event", fontsize=15, fontweight="bold", color=INK, va="top", linespacing=1.2)
for k, (g, n) in enumerate((("QuakeXNet", 9), ("Pickers", 7), ("Amplitude", 5))):
    fig.text(0.645, 0.62 - k * 0.15, f"{n}", fontsize=30, fontweight="bold", color=GC[g], va="top"); fig.text(0.7, 0.605 - k * 0.15, g.lower(), fontsize=13, color=INK2, va="top")
box(fig, 0.83, 0.38, 0.14, 0.28, "#e8f1fc"); fig.text(0.84, 0.635, "Stage 2", fontsize=15, fontweight="bold", color=COL["su"], va="top")
fig.text(0.84, 0.585, "boosted decision\ntrees (300)\n\n→ earthquake\n→ explosion\n→ surface event", fontsize=12, color=INK2, va="top", linespacing=1.4)
for a_, b_ in (((0.24, 0.66), (0.3, 0.69)), ((0.24, 0.6), (0.3, 0.47)), ((0.24, 0.55), (0.3, 0.25)), ((0.57, 0.69), (0.63, 0.62)), ((0.57, 0.47), (0.63, 0.47)),
               ((0.57, 0.25), (0.63, 0.32)), ((0.79, 0.52), (0.83, 0.52))):
    arrow(fig, a_, b_)
fig.text(0.04, 0.1, "Stage 1 is trained on the whole Pacific Northwest and is the same everywhere. Stage 2 is small and local: it learns how this network sees\n"
         "each class (which stations are loudest, what the pickers find), so it is trained on Rainier events.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "src/retrain/event_net.py (features and classifier), models/quakexnet_v13 (stage 1). Pickers run through SeisBench.")
fig.savefig(f"{OUT}/8_overview.png"); plt.close(fig)

# ---------- 9: inputs ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The 21 input features of stage 2", "Bar = drop in test-A macro F1 when that one feature is shuffled (bigger = the model leans on it more)")
order = sorted(cols, key=lambda c: (list(GC).index(grp[c]), -imp[c]))
a = fig.add_axes([0.33, 0.08, 0.36, 0.74]); yy = np.arange(len(order))[::-1]
a.barh(yy, [max(imp[c], 0) for c in order], 0.66, color=[GC[grp[c]] for c in order])
for yv, c in zip(yy, order):
    a.text(-0.002, yv, LAB[c] + ("  ★" if c == "top_d_summit" else ""), ha="right", va="center", fontsize=11.5, color=INK)
    a.text(max(imp[c], 0) + 0.001, yv, f"{imp[c]:.3f}" if imp[c] > 0.0005 else "≈ 0", va="center", fontsize=10, color=INK2)
a.set_yticks([]); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.spines["left"].set_visible(False); a.set_xlim(0, max(imp.values()) * 1.2)
a.tick_params(axis="x", labelsize=10.5)
t = fig.add_axes([0.73, 0.08, 0.25, 0.74]); t.axis("off")
for k, g in enumerate(GC): t.text(0, 0.99 - k * 0.055, "■ " + g + f" ({sum(grp[c] == g for c in cols)})", fontsize=13, color=GC[g], fontweight="bold", va="top")
t.text(0, 0.78, "One QuakeXNet number carries\nthe most: mean p(explosion).\nAmplitude and picker features\noverlap, so each one alone\nlooks small. As groups they\nmatter: drop all QuakeXNet\nfeatures → F1 ≈ 0.91; drop\namplitude + pickers → 0.91.\n\n★ the only feature tied to\nRainier's summit. Retrained\nwithout it: F1 0.944 → 0.935.\n\nS picks and earthquake-onset\nflags are counted at the 20\nstations within 15 km of the\nsummit.",
       fontsize=11.5, color=INK2, va="top", linespacing=1.4)
foot(fig, f"Permutation importance, 20 shuffles per feature, test A (PNSN analyst events 2021–22, n = {len(A)}); this fit: macro F1 {base:.3f}.")
fig.savefig(f"{OUT}/9_inputs.png"); plt.close(fig)

# ---------- 10: training + performance ----------
def fair(path):
    r = {}
    for line in open(path):
        if line.startswith(("A", "B")) and not line.startswith(("A: ", "B: ")): r[line[:31].strip()] = [float(v) for v in line[31:].split()]
    return r
m = fair(f"{EN}/fair_v13.txt"); j = 3
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What it was trained on, and how it does", "Both stages are trained only on events before 2021 and tested on 2021–22")
box(fig, 0.04, 0.12, 0.44, 0.68, TINT)
fig.text(0.06, 0.77, "Trained on", fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.71, "Stage 1 · QuakeXNet v13", fontsize=13.5, fontweight="bold", color=GC["QuakeXNet"], va="top")
fig.text(0.06, 0.665, "PNWML analyst picks 2002–2020, whole Pacific NW:\n18.4k earthquake, 9.7k explosion, 6.9k surface-event\nrecordings + 5,384 summit surface-event recordings.\nOnset anywhere in the window; half buried in noise.",
         fontsize=12, color=INK2, va="top", linespacing=1.4)
fig.text(0.06, 0.45, "Stage 2 · event-level classifier", fontsize=13.5, fontweight="bold", color=COL["su"], va="top")
fig.text(0.06, 0.405, "Rainier events 2010–2020 (PNSN analyst labels):\n800 earthquakes, 219 explosions, 800 surface events\n+ 800 picker-confirmed summit surface events.\nClasses weighted equally; fixed settings, no tuning.",
         fontsize=12, color=INK2, va="top", linespacing=1.4)
fig.text(0.52, 0.77, "How it does (2021–22, never seen)", fontsize=16, fontweight="bold", color=INK, va="top")
rows = [("macro F1, PNSN analyst events (test A)", f"{m['A_macro_f1'][j]:.2f}", INK), ("earthquakes labelled right", f"{100 * m['A eq->eq'][j]:.0f}%", COL["eq"]),
        ("explosions labelled right", f"{100 * m['A px->px'][j]:.0f}%", COL["px"]), ("surface events labelled right", f"{100 * m['A su->su'][j]:.0f}%", COL["su"]),
        ("summit detections called explosion (test B)", f"{100 * m['B px'][j]:.1f}%", INK),
        ("macro F1, weak events (≤3 stations > 10 dB)", f"{m['A macro_f1 | n10 <=3 (n=27)'][j]:.2f}", BAD)]
for k, (lab, v, c) in enumerate(rows):
    yv = 0.69 - k * 0.093
    fig.text(0.52, yv, v, fontsize=26, fontweight="bold", color=c, va="top"); fig.text(0.655, yv - 0.012, lab, fontsize=12.5, color=INK2, va="top")
foot(fig, "Test A: 428 eq, 72 px, 248 su (PNSN analysts). Test B: 1,000 random summit detections, where nobody blasts. /data/wsd01/ak287/event_net/fair_v13.txt.")
fig.savefig(f"{OUT}/10_train_perf.png"); plt.close(fig)

# ---------- 11: other volcanoes ----------
r = pd.read_csv("/data/wsd01/ak287/other_volcanoes/results.csv"); r = r[r.source == "pnsn"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Other Cascade volcanoes: stage 1 transfers, stage 2 is untested",
     "QuakeXNet alone (no event-level classifier): share of PNSN analyst events labelled right, 2010–25, stations within 25 km summed")
vols = [("helens", "Mount St Helens"), ("hood", "Mount Hood"), ("baker", "Mount Baker")]
for k, (c, nm) in enumerate((("su", "surface events"), ("eq", "earthquakes"))):
    a = fig.add_axes([0.06 + k * 0.33, 0.22, 0.28, 0.47]); x = np.arange(3); wb = 0.36
    for s, (mod, colr, lab) in enumerate((("v3", V3, "old v3"), ("v13", COL[c], "new v13"))):
        vals = []; ns = []
        for v, _ in vols:
            d = r[(r.volcano == v) & (r.model == mod) & (r.cls == c)]; vals.append((d.pred == c).mean()); ns.append(len(d))
        a.bar(x + (s - 0.5) * wb, vals, wb, color=colr, label=lab)
        for xx, vv in zip(x + (s - 0.5) * wb, vals): a.text(xx, vv + 0.015, f"{100 * vv:.0f}%", ha="center", fontsize=11.5, fontweight="bold" if mod == "v13" else None)
    a.set_xticks(x, [f"{n.replace('Mount ', '')}\nn = {q}" for (_, n), q in zip(vols, ns)], fontsize=11.5); a.set_ylim(0, 1.08)
    a.yaxis.set_major_formatter(lambda q_, _: f"{100 * q_:.0f}%"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    a.set_title(nm + " labelled right", loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=12)
    if k == 1: fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=V3), plt.Rectangle((0, 0), 1, 1, color=COL["su"]), plt.Rectangle((0, 0), 1, 1, color=COL["eq"])], labels=["old v3", "new v13 (surface)", "new v13 (earthquake)"], frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0.04, 0.83), ncol=3)
t = fig.add_axes([0.72, 0.18, 0.26, 0.58]); t.axis("off")
t.text(0, 1.0, "Reading it", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.92, "• Helens and Hood: ~90% of surface\n  events and earthquakes right; the\n  same on 2023–25 events neither\n  model saw. v13 gains on earth-\n  quakes, v3 is a bit better on su.\n\n• Baker fails: 70% of surface\n  events become 'explosion'. They\n  are short and impulsive (~3 s rise,\n  ~21 s long vs 6 s / 37 s at Rainier).\n\n• Stage 2 has not been tested\n  elsewhere: it needs pickers and\n  a few hundred local labelled\n  events to retrain.",
       fontsize=12, color=INK2, va="top", linespacing=1.4)
foot(fig, "Events within 15 km of each summit (explosions 20 km); label = class with the largest probability summed over up to 12 stations. Adams and Glacier Peak: too few events.\n"
          "/data/wsd01/ak287/other_volcanoes/report.txt (src/retrain/other_volcanoes.py).")
fig.savefig(f"{OUT}/11_other_volcanoes.png"); plt.close(fig)
print("ok", round(base, 3))
