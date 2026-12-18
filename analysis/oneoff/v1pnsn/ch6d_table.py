import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from event_net import event_feats
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch6_event_level"
INK, INK2, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; AMB = "#eda100"
GC = {"QuakeXNet": "#7a5cc7", "Amplitude": "#c47a12", "Pickers": "#2f8f8f"}; GB = {"QuakeXNet": "#f3f0fb", "Amplitude": "#fbf4ea", "Pickers": "#ecf6f6"}
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": BG})
f = event_feats("/data/wsd01/ak287/event_net", "v13"); t = f[(f.split == "train") & (f.source == "pnsn")]
med = t.groupby("cls").median(numeric_only=True)
R = [("QuakeXNet", "q_eq_mean", "mean p(earthquake)", "average earthquake probability over the detecting stations*", 2),
     ("QuakeXNet", "q_px_mean", "mean p(explosion)", "average explosion probability over the detecting stations*", 2),
     ("QuakeXNet", "q_su_mean", "mean p(surface)", "average surface-event probability over the detecting stations*", 2),
     ("QuakeXNet", "q_eq_vote", "vote share earthquake", "share of detecting stations* whose top class is earthquake", 2),
     ("QuakeXNet", "q_px_vote", "vote share explosion", "share of detecting stations* whose top class is explosion", 2),
     ("QuakeXNet", "q_su_vote", "vote share surface", "share of detecting stations* whose top class is surface event", 2),
     ("QuakeXNet", "q_eq_top3", "p(earthquake), 3 loudest", "average earthquake probability at the 3 loudest stations", 2),
     ("QuakeXNet", "q_px_top3", "p(explosion), 3 loudest", "average explosion probability at the 3 loudest stations", 2),
     ("QuakeXNet", "q_su_top3", "p(surface), 3 loudest", "average surface-event probability at the 3 loudest stations", 2),
     ("Amplitude", "top_d_summit", "distance to summit (km) ★", "how far the 3 loudest stations are from the summit, weighted by amplitude", 1),
     ("Amplitude", "amp_decay", "amplitude decay", "how fast log amplitude falls with distance from the loudest station (per km)", 3),
     ("Amplitude", "amp_corr", "decay fit (r)", "how cleanly amplitude falls with distance (correlation; −1 = perfectly)", 2),
     ("Amplitude", "n_snr10", "stations > 10 dB", "stations where the event is at least 10 dB above the noise before it", 0),
     ("Amplitude", "n_det", "detecting stations †", "stations with p(noise) < 0.5 and SNR ≥ 6 dB (uses QuakeXNet)", 0),
     ("Pickers", "nS", "S picks", "stations within 15 km with an S pick (PhaseNet, volcano weights, ≥ 0.5)", 0),
     ("Pickers", "nE", "earthquake-onset flags", "stations within 15 km where the a4 picker says 'earthquake onset' (≥ 0.5)", 0),
     ("Pickers", "nP", "surface-event onsets", "stations where the a4 picker finds a surface-event onset (≥ 0.5)", 0),
     ("Pickers", "ps_share", "share with P and S", "share of stations with both a P and an S pick (PhaseNet, STEAD weights)", 2),
     ("Pickers", "sp_med", "median S − P (s)", "median S-minus-P time over stations with both picks", 1),
     ("Pickers", "p_slowness", "P moveout (s/km)", "how fast the P arrival time grows with distance from the loudest station", 2),
     ("Pickers", "p_corr", "P moveout fit (r)", "how straight that line is (correlation; 1 = arrivals march out cleanly)", 2)]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "THE LABELLING MODEL", fontsize=12, color=AMB, fontweight="bold", va="top")
fig.text(0.04, 0.918, "The 21 inputs of the event-level classifier", fontsize=22, fontweight="bold", color=INK, va="top")
a = fig.add_axes([0.03, 0.06, 0.95, 0.8]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
X = [0.0, 0.035, 0.235, 0.78, 0.855, 0.93]; top = 0.975; h = 0.0435
a.text(X[1], top, "feature", fontsize=11, fontweight="bold", color=MUTED, va="center"); a.text(X[2], top, "what it means", fontsize=11, fontweight="bold", color=MUTED, va="center")
a.text(X[3] + 0.03, top + 0.02, "median in training events", fontsize=10, color=MUTED, ha="center", va="center")
for x, c, nm in zip(X[3:], ["eq", "px", "su"], ["eq", "px", "su"]): a.text(x + 0.03, top - 0.005, nm, fontsize=11.5, fontweight="bold", color=COL[c], ha="center", va="center")
y = top - 0.045; prev = None
for g, key, name, desc, dp in R:
    if g != prev:
        n = sum(r[0] == g for r in R)
        a.add_patch(Rectangle((0, y - h * n + h / 2), 1, h * n, color=GB[g], lw=0))
        a.text(0.012, y - h * (n - 1) / 2, g, rotation=90, fontsize=11.5, fontweight="bold", color=GC[g], ha="center", va="center")
        prev = g
    a.text(X[1], y, name, fontsize=11, color=INK, va="center", fontweight="bold"); a.text(X[2], y, desc, fontsize=10.5, color=INK2, va="center")
    for x, c in zip(X[3:], ["eq", "px", "su"]):
        v = med.loc[c, key]; s = "–" if pd.isna(v) else (f"{v:.{dp}f}" if dp else f"{v:.0f}")
        a.text(x + 0.03, y, s, fontsize=11, color=INK, ha="center", va="center")
    y -= h
fig.text(0.04, 0.012, "* detecting stations: p(noise) < 0.5 and SNR ≥ 6 dB.  ★ the only feature tied to Rainier's summit.  † amplitude group but uses QuakeXNet.  Stations: all UW/CC within 22 km.\n"
         "a4 = deep-learning picker trained on surface events, with an extra class for earthquake onsets. Picks within −20…+40 s. Medians: PNSN events 2010–20.",
         fontsize=9.5, color=MUTED, va="bottom", linespacing=1.4)
fig.savefig(f"{OUT}/9b_feature_table.png"); plt.close(fig)
print(med[[r[1] for r in R]].T.round(3).to_string())
