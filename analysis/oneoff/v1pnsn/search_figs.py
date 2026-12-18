import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch5_new_model"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
V3, AMB, BAD, GOOD, TINT = "#9a9993", "#eda100", "#d03b3b", "#1baf7a", "#f4f3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
G = {"v3": 0.26, "v5": 0.53, "v6": 0.34, "v7": 0.52, "v8": 0.52, "v9": 0.41, "v10": 0.35, "v11": 0.48, "v12": 0.58}
pc = lambda v: f"{100 * v:.0f}%"

def slide(fn, step, title, sub, susp, why, tries, vers, lesson):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    fig.text(0.04, 0.955, step, fontsize=13, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.915, title, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.855, sub, fontsize=13.5, color=INK2, va="top")
    L = fig.add_axes([0.04, 0.17, 0.56, 0.64]); L.axis("off"); L.set_xlim(0, 1); L.set_ylim(0, 1)
    L.text(0, 0.98, "The suspicion", fontsize=15, fontweight="bold", color=INK, va="top")
    L.text(0, 0.9, susp, fontsize=13, color=INK, va="top", linespacing=1.4)
    L.text(0, 0.9 - 0.075 * (susp.count("\n") + 1), why, fontsize=12, color=INK2, va="top", linespacing=1.4)
    n1, n2 = susp.count("\n") + 1, (why.count("\n") + 1) if why else 0
    y = 0.9 - 0.075 * n1 - 0.07 * n2 - 0.07; L.text(0, y, "What we tried", fontsize=15, fontweight="bold", color=INK, va="top"); y -= 0.085
    for v, txt in tries:
        g = G[v]; col = BAD if g >= 0.45 else AMB
        L.add_patch(FancyBboxPatch((0.008, y - 0.05), 0.075, 0.055, boxstyle="round,pad=0.006,rounding_size=0.012", color=col, lw=0))
        L.text(0.0455, y - 0.022, v, fontsize=13, fontweight="bold", color="white", ha="center", va="center")
        L.text(0.1, y, txt, fontsize=12.5, color=INK2, va="top", linespacing=1.35); y -= 0.06 * (txt.count("\n") + 1) + 0.035
    a = fig.add_axes([0.67, 0.25, 0.29, 0.5]); ks = ["v3"] + vers; x = np.arange(len(ks))
    cols = [V3] + [BAD if G[k] >= 0.45 else AMB for k in vers]
    a.bar(x, [G[k] for k in ks], 0.6, color=cols)
    for i, k in enumerate(ks): a.text(i, G[k] + 0.015, pc(G[k]), ha="center", fontsize=14, fontweight="bold")
    a.axhline(0.26, color=V3, lw=1.5, ls=(0, (4, 3))); a.set_ylim(0, 0.7); a.set_xticks(x, ["v3\n(old)"] + vers, fontsize=13)
    a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    a.set_title("Summit gate: detections called px\n(lower is better; must beat old v3)", loc="left", fontsize=13, color=INK, fontweight="bold")
    fig.patches.append(FancyBboxPatch((0.04, 0.078), 0.92, 0.07, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure, color=TINT, lw=0))
    fig.text(0.055, 0.113, "Lesson:  " + lesson, fontsize=13.5, color=INK, fontweight="bold", va="center")
    fig.text(0.04, 0.012, "Gate = px / (px + su) on the same 96 summit station-days (OBSR, PR04, RCM, RCS, STAR; 2014, 2016, 2019).\nNobody blasts there, so lower is better. src/retrain/train.py, gate_compare.py.",
             fontsize=10.5, color=MUTED, va="bottom")
    fig.savefig(f"{OUT}/{fn}"); plt.close(fig)

slide("3a_snr.png", "TRY 1 OF 3  ·  v5, v6", "Was the model calling every weak signal an explosion?",
      "v4's summit damage was in weak detections: at OBSR, 95% of detections below SNR 2 became px",
      "In training, surface events were loud and blasts quiet:\nmedian 31 dB vs 24 dB; below 15 dB, 1,212 blasts vs 382 su.",
      "So the model may have learned 'weak and not a quake = blast'.",
      [("v5", "Bury events in real noise, down to 5 dB,\nso every class is seen weak as well as loud."),
       ("v6", "v5 + remove the instrument response (ground velocity,\nnot counts), so every station's signal looks alike.")],
      ["v5", "v6"], "it helped (v6 is the best of the search) but still did worse than the old model.")
slide("3b_station.png", "TRY 2 OF 3  ·  v7, v8, v9", "Was the model recognising stations instead of signals?",
      "Surface events came from few stations, blasts from many",
      "su: 121 stations, top 10 hold 68%. px: 455 stations, 347 of them\nnever recorded a surface event.",
      "So 'this station → this class' was an easy shortcut.",
      [("v7", "Balance the stations: rare stations drawn more often,\nvalidate on 15% of stations the model never saw."),
       ("v8", "Teach it Rainier's own background: half the noise\nexamples from quiet windows at 15 Rainier stations."),
       ("v9", "v8 + a random site response on half the events,\nso a station's frequency colouring is not a clue.")],
      ["v7", "v8", "v9"], "worse. Balancing down-weighted RCM, RCS, STAR (the target), and Rainier noise hurt.")
slide("3c_noise_aug.png", "TRY 3 OF 3  ·  v10, v11, v12", "Was it the noise we trained on, or the way we showed the data?",
      "v8 got worse when we added Rainier noise, so we looked at that noise, and at the inputs",
      "The 'quiet' Rainier noise was not quiet, and su and px\nrecordings differed in how many components they had.",
      "39% of Rainier noise windows held small events (taught as noise);\n15% were swamped by long-period drift. su had all 3 components in\n41% of recordings, px in 71%: '3 components = blast' was possible.",
      [("v10", "v6 + cleaned noise: drop windows flagged by drift,\na phase picker or a transient test; half from Rainier."),
       ("v11", "Same, but cleaned regional noise only."),
       ("v12", "Three augmentations at once: equal weakness per class,\ndrop or rotate E/N components, same answer when buried.")],
      ["v10", "v11", "v12"], "cleaning undid v8's damage but never beat v3. The cause was not noise, stations or inputs.")
print("ok")
