import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch5_new_model"; MD = f"{R0}/models"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
V3, AMB, BAD, GOOD, TINT, CHG = "#9a9993", "#eda100", "#d03b3b", "#1baf7a", "#f4f3ee", "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
GATE = {"v3": (0.26, 9062), "v5": (0.53, 3998), "v6": (0.34, 4676), "v7": (0.52, 2438), "v8": (0.52, 3064), "v9": (0.41, 4492), "v10": (0.35, 5789),
        "v11": (0.48, 4618), "v12": (0.58, 1719), "v13": (0.12, 6969)}
EV = {"v4": "quakexnet_v4/eval_snr", "v5": "quakexnet_v5/eval_snr", "v6": "quakexnet_v6/eval_snr", "v7": "quakexnet_v7/eval_snr", "v8": "quakexnet_v9/eval_snr_pnwml",
      "v9": "quakexnet_v9/eval_snr_pnwml", "v10": "quakexnet_v10/eval_snr_pnwml", "v11": "quakexnet_v10/eval_snr_pnwml", "v12": "quakexnet_v12/eval_snr_pnwml", "v13": "quakexnet_v13/eval_snr_pnwml"}
def metrics(v, m):
    d = pd.read_csv(f"{MD}/{EV[v]}/eval_snr.csv")
    if m not in d.model.values: d = pd.read_csv(f"{MD}/{EV[m]}/eval_snr.csv")
    if "stations" in d: d = d[d.stations == "all"]
    x = d[d.model == m].set_index("snr")
    return [x.loc["clean", "macro_f1"], x.loc["clean", "su->px"], x.loc["12dB", "su->px"], x.loc["clean", "px->su"]]

TR0 = "PNWML 2002–2020, 85% of events: 18.4k eq, 9.7k px,\n6.9k su recordings + noise. Onset anywhere −30…+90 s."
VA0 = "The other 15% of 2002–2020 events (random by event).\nOnly used to pick the best training epoch."
TE0 = "2021–22 recordings (3.3k eq, 2.1k px, 500 su): never\nseen in training; the same for every version."
M = {
 "v4": dict(date="28 Oct", parent="v3", q="Fix the position problem: show events anywhere in the window",
   tr=("CHANGED", "Same PNWML events as v3, but the onset placed anywhere\n−30…+90 s (v3 saw only 5–40 s). Raw counts."), va=("", VA0), te=("", TE0),
   res="Blasts called su 25% → 3%. But surface events called px 10% → 20%.\nContinuous summit data 2010–21: OBSR 10% → 68%, PR04 22% → 88% px.",
   con="Position problem fixed, but summit surface events (mostly weak ones) became 'explosions'.\nSuspicion: in training su were loud and px quiet (31 vs 24 dB) → 'weak = blast'."),
 "v5": dict(date="28 Oct", parent="v4", q="Is it 'weak signal = explosion'? Show every class weak",
   tr=("CHANGED", "v4 + half the event windows buried in real noise,\ndown to 5 dB, so every class is seen weak and loud."),
   va=("CHANGED", "Same 15% of events; best epoch now chosen on clean\nand noise-buried validation together."), te=("", TE0),
   res="Weak-event F1 up (at 12 dB 0.60 → 0.73), but su called px at 12 dB got worse (28% → 35%).\nGate 53%. Stations with no training su (SHUK, MBW, YOCR) called ~all su px.",
   con="Burying alone does not fix it, and station differences look like a clue.\nNext: remove the instrument response so every station records the same units."),
 "v6": dict(date="28 Oct", parent="v5", q="Do instrument differences matter? Use ground velocity",
   tr=("CHANGED", "v5 recipe, but every recording rebuilt in ground velocity\n(instrument response removed), not raw counts."),
   va=("", "Same 15% of events (velocity copies); best epoch on\nclean + buried validation."), te=("", "Same 2021–22 recordings, in velocity."),
   res="su called px back to v3's level on clean data (12%); at 12 dB 35% → 18%. Gate 53% → 34%.\nBut OBSR 38% vs v3 8%, and below SNR 3 still 53% px (v3 8%).",
   con="Best of the search: units matter. Still worse than the old model at the summit.\nNext suspects: a station shortcut, Rainier's own noise, site response."),
 "v7": dict(date="28 Oct", parent="v6", q="Is the model recognising stations instead of signals?",
   tr=("CHANGED", "v6 + rare stations drawn more often (weight 1/√n):\nsu now spread over ~69 stations instead of ~15."),
   va=("CHANGED", "15% of STATIONS held out (never a Rainier station),\nso validation scores stations the model never saw."), te=("", TE0),
   res="Test ≈ v6 (F1 0.75 vs 0.77; su→px at 12 dB 19% vs 18%), no gap on unseen stations.\nGate 52%; summit su found 4,676 → 2,438.",
   con="Station shortcut is not the main cause. Balancing down-weighted RCM, RCS and STAR,\nthe biggest su stations and exactly our target. Rejected."),
 "v8": dict(date="29 Oct", parent="v6", q="Teach the model Rainier's own background noise",
   tr=("CHANGED", "v6 + half the noise (noise examples and burial noise)\nfrom 8,511 quiet windows at 15 Rainier stations."),
   va=("CHANGED", "Same 15% of events; validation noise uses the same\nRainier / regional mix."), te=("", TE0),
   res="su called px went up: clean 12% → 16%, at 12 dB 18% → 26%.\nGate 52% (OBSR 65%, STAR 68%).",
   con="Rainier noise made it worse. Checked later: 39% of these 'quiet' windows held\nsmall events and 15% were drift, so real events were taught as 'noise'."),
 "v9": dict(date="29 Oct", parent="v8", q="Hide each station's site response",
   tr=("CHANGED", "v8 + a random smooth site response (≤6 dB tilt and bump)\non half the event windows, same on all components."),
   va=("", "As v8."), te=("", TE0),
   res="Better than v8 everywhere: su called px clean 16% → 12%, gate 52% → 41%.\nStill not better than v6 (34%).",
   con="Site colouring is a small clue, not the cause."),
 "v10": dict(date="29 Oct", parent="v6", q="Clean the noise, then add Rainier noise back",
   tr=("CHANGED", "v6 + noise cleaned (drop windows flagged by drift, a phase\npicker or a transient test); half the noise from Rainier."),
   va=("CHANGED", "Same 15% of events; cleaned validation noise."), te=("", TE0),
   res="Best test F1 so far (0.785 clean, 0.775 at 12 dB). Gate 35% ≈ v6; summit su found\n4,676 → 5,789. su called px at 12 dB still 25%.",
   con="Cleaning undid v8's damage but did not fix 'surface event → explosion'."),
 "v11": dict(date="29 Oct", parent="v6", q="Cleaned regional noise only, no Rainier noise",
   tr=("CHANGED", "v6 + cleaned regional (PNWML) noise; no Rainier noise."),
   va=("CHANGED", "Same 15% of events; cleaned validation noise."), te=("", TE0),
   res="Gate 48% vs v6 34%, although only the noise cleaning differs.\nTest about the same as v6 (F1 0.77).",
   con="A big jump from a small change: single training runs vary a lot, so gaps of ~10 points\nbetween versions may be partly chance. None of the noise changes beat v3."),
 "v12": dict(date="29 Oct", parent="v6", q="Force the model to ignore loudness and component count",
   tr=("CHANGED", "v6 + three augmentations: 70% buried, same SNR range for\nevery class; E/N dropped (40%) or rotated; same answer\nrequired clean and buried."),
   va=("", "As v6."), te=("", TE0),
   res="Worse everywhere: gate 58% (STAR 84%), summit su found 1,719;\nsu called px clean 12% → 21%.",
   con="Tricks on the inputs cannot fix it. After eight tries, look at the training data itself:\ntraining su last ~17 s, summit su ~8 s."),
 "v13": dict(date="30 Oct", parent="v6", q="Add real summit surface events to training",
   tr=("CHANGED", "v6 recipe + 3,098 picker-confirmed summit su events\n(2010–20: 5,384 recordings, ≤600 per station)."),
   va=("CHANGED", "Same rule; now also holds 15% of those summit su events."),
   te=("CHANGED", "Same 2021–22 test, plus a summit test:\n2,820 summit su recordings from 2021–22."),
   res="Gate 12%: the first to beat v3 (26%). Test F1 0.776 (v6 0.771). Summit test: su called px\nv6 40% → v13 27% (v3 20%). Cost: blasts called su at 12 dB 7% → 11%.",
   con="The fix was data: show the model what short summit surface events look like.\nChosen model. Still slightly worse than v3 at OBSR (14 vs 8%) and STAR (9 vs 5%)."),
}

def card(ax, y, h, label, tag, txt):
    changed = tag == "CHANGED"
    ax.add_patch(FancyBboxPatch((0.005, y - h), 0.99, h - 0.012, boxstyle="round,pad=0.004,rounding_size=0.015", color=CHG if changed else TINT, lw=0))
    ax.text(0.03, y - 0.035, label, fontsize=13.5, fontweight="bold", color=INK, va="top")
    ax.text(0.97, y - 0.035, "changed" if changed else "same", fontsize=11, fontweight="bold", color="#b07a00" if changed else MUTED, va="top", ha="right")
    ax.text(0.03, y - 0.095, txt, fontsize=12, color=INK2, va="top", linespacing=1.35)

for i, (v, d) in enumerate(M.items()):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    fig.text(0.04, 0.955, f"MODEL {v}  ·  {d['date']} 2026  ·  built on {d['parent']}", fontsize=13, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.915, d["q"], fontsize=22, fontweight="bold", color=INK, va="top")
    L = fig.add_axes([0.035, 0.29, 0.47, 0.57]); L.axis("off"); L.set_xlim(0, 1); L.set_ylim(0, 1)
    hs = [0.36, 0.3, 0.3] if d["tr"][1].count("\n") >= 2 else [0.32, 0.32, 0.32]
    y = 1.0
    for lab, key, h in (("Training", "tr", hs[0]), ("Validation", "va", hs[1]), ("Test", "te", hs[2])):
        card(L, y, h, lab, *d[key]); y -= h
    # gate panel
    g = fig.add_axes([0.56, 0.36, 0.17, 0.44])
    if v == "v4":
        st = ["OBSR", "PR04"]; o = [0.10, 0.22]; n = [0.68, 0.88]; x = np.arange(2); w = 0.36
        g.bar(x - w / 2, o, w, color=V3); g.bar(x + w / 2, n, w, color=BAD)
        for xx, vv in zip(list(x - w / 2) + list(x + w / 2), o + n): g.text(xx, vv + 0.02, f"{100 * vv:.0f}%", ha="center", fontsize=11.5, fontweight="bold")
        g.set_xticks(x, st, fontsize=12); g.set_ylim(0, 1)
        g.set_title("Summit px share, 2010–21\n(grey v3 · red v4)", loc="left", fontsize=12.5, fontweight="bold", color=INK)
    else:
        ks = ["v3"] + ([d["parent"]] if d["parent"] in GATE and d["parent"] != "v3" else []) + [v]; x = np.arange(len(ks))
        vals = [GATE[k][0] for k in ks]; cols = [V3] * (len(ks) - 1) + [GOOD if GATE[v][0] < 0.26 else (BAD if GATE[v][0] >= 0.45 else AMB)]
        if len(ks) == 3: cols[1] = "#c9c8c1"
        g.bar(x, vals, 0.62, color=cols)
        for j, k in enumerate(ks): g.text(j, vals[j] + 0.015, f"{100 * vals[j]:.0f}%", ha="center", fontsize=12.5, fontweight="bold")
        g.axhline(0.26, color=V3, lw=1.3, ls=(0, (4, 3))); g.set_xticks(x, ks, fontsize=12); g.set_ylim(0, 0.7)
        g.set_title("Summit gate: px share\n(lower is better)", loc="left", fontsize=12.5, fontweight="bold", color=INK)
    g.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); g.tick_params(labelsize=10.5); g.grid(axis="y", color=GRID); g.set_axisbelow(True)
    # test table
    t = fig.add_axes([0.765, 0.33, 0.22, 0.5]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
    t.text(0, 0.99, "Test set (2021–22)", fontsize=12.5, fontweight="bold", color=INK, va="top")
    cols_ = ["v3"] + ([d["parent"]] if d["parent"] != "v3" else []) + [v]
    vals = {c: metrics(v, c) for c in cols_}
    xs = [0.52, 0.72, 0.92][-len(cols_):] if len(cols_) == 3 else [0.62, 0.9]
    for x_, c in zip(xs, cols_): t.text(x_, 0.86, c, fontsize=11.5, fontweight="bold", color=INK if c == v else MUTED, ha="center", va="top")
    names = ["macro F1", "su → px", "su → px 12 dB", "px → su"]
    for r, nm in enumerate(names):
        yy = 0.74 - r * 0.15; t.text(0, yy, nm, fontsize=11, color=INK2, va="top")
        for x_, c in zip(xs, cols_):
            val = vals[c][r]; s = f"{val:.2f}" if r == 0 else f"{100 * val:.0f}%"
            t.text(x_, yy, s, fontsize=12.5, color=INK if c == v else INK2, fontweight="bold" if c == v else None, ha="center", va="top")
    t.text(0, 0.1, "lower is better except F1;\nsu → px = surface events called\nexplosions, px → su the reverse", fontsize=9.5, color=MUTED, va="top", linespacing=1.3)
    # result + conclusion
    fig.text(0.04, 0.268, "Result", fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.14, 0.268, d["res"], fontsize=12.5, color=INK2, va="top", linespacing=1.4)
    fig.patches.append(FancyBboxPatch((0.035, 0.075), 0.93, 0.1, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure, color=TINT, lw=0))
    fig.text(0.05, 0.157, "Conclusion", fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.165, 0.157, d["con"], fontsize=12.5, color=INK, fontweight="bold", va="top", linespacing=1.4)
    fig.text(0.04, 0.01, "Gate = px / (px + su) on the same 96 summit station-days (nobody blasts there). Test = 2021–22 recordings at 6 onset positions (~34k windows).\n"
             "12 dB = the same windows buried in random noise; these numbers move ±2 points between evaluation runs. models/quakexnet_v*/eval_snr*.", fontsize=9.5, color=MUTED, va="bottom")
    fig.savefig(f"{OUT}/m_{int(v[1:]):02d}.png"); plt.close(fig)
print("ok")
