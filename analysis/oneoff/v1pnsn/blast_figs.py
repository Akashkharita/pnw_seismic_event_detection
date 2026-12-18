import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_association"
WF = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/blast_wf"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; SHAKE = "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
X = json.load(open(f"{R0}/data/label_rules/assoc_example.json")); t0 = UTCDateTime("2018-11-30T20:39:02.42")
rec = [r for r in X["recs"] if r["sta"] == "PR05"][0]; tc = np.array(rec["t"]); P = {k: np.array(rec[k]) for k in ("su", "px", "eq")}
st = read(f"{WF}/PR05.mseed").merge(fill_value=0); st.detrend("demean"); st.taper(0.05); st.filter("bandpass", freqmin=1, freqmax=20, corners=4, zerophase=True)
tr = st[0]; tt = tr.times() + (tr.stats.starttime - t0); y = tr.data / np.abs(tr.data[(tt > 0) & (tt < 120)]).max()
L, R = -110, 200
# ---------- 2: blast windows ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "One blast reads 'su' or 'px' depending on where it sits in the window", "PNSN blast uw61506017 at station PR05 (~90 km away). QuakeXNet looks at 100 s windows, one every 10 s.")
a = fig.add_axes([0.07, 0.43, 0.63, 0.4]); a.axvspan(15, 60, color=SHAKE, lw=0, zorder=0)
a.plot(tt, y * 0.9, color=INK, lw=0.5); a.set_xlim(L, R); a.set_ylim(-1.1, 4.4); a.set_yticks([]); a.spines["left"].set_visible(False); a.grid(axis="y", visible=False)
a.text(37, -1.05, "blast arrives", ha="center", va="bottom", fontsize=11.5, color="#b07a00")
W = [(0, "A", "su"), (40, "B", "px"), (80, "C", "su")]
for k, (c_, lab, cls) in enumerate(W):
    j = int(np.argmin(np.abs(tc - c_))); p = P[cls][j]; yy = 1.35 + k * 1.0
    a.add_patch(plt.Rectangle((c_ - 50, yy), 100, 0.62, fc=COL[cls], alpha=0.18, ec=COL[cls], lw=1.6))
    a.text(c_ - 47, yy + 0.31, f"window {lab}", va="center", fontsize=12, color=INK, fontweight="bold")
    a.text(c_ + 47, yy + 0.31, f"{cls} {p:.2f}", va="center", ha="right", fontsize=12.5, color=COL[cls], fontweight="bold")
b = fig.add_axes([0.07, 0.12, 0.63, 0.25], sharex=a); b.axvspan(15, 60, color=SHAKE, lw=0, zorder=0)
for cls in ("su", "px"): b.plot(tc, P[cls], color=COL[cls], lw=2.4, label=f"P({cls})")
for c_, lab, cls in W:
    j = int(np.argmin(np.abs(tc - c_))); b.plot(tc[j], P[cls][j], "o", ms=10, color=COL[cls], mec=INK, mew=1.2); b.text(tc[j], P[cls][j] + 0.08, lab, ha="center", fontsize=12, fontweight="bold")
b.set_ylim(0, 1.05); b.set_ylabel("probability"); b.set_xlabel("window centre, seconds from the PNSN origin"); b.legend(frameon=False, loc="upper left", fontsize=12, ncol=2)
t = fig.add_axes([0.74, 0.12, 0.24, 0.71]); t.axis("off")
t.text(0, 1.0, "Three windows, one blast", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "A  blast in the right half\n   → su\n\nB  blast near the start,\n   as in training → px\n\nC  only the coda left\n   → su again", fontsize=13, color=INK2, va="top", family="DejaVu Sans Mono", linespacing=1.35)
t.text(0, 0.42, "PR05 has two detections:\nan su one (starts −30 s,\npeaks at A) and a px one\n(starts +10 s, peaks at B).\n\nBoth start inside v1's group,\nand the stronger, su (0.81),\nbecame PR05's vote.", fontsize=12.5, color=INK, va="top", linespacing=1.35)
foot(fig, "Waveform: CC.PR05 BHZ, 1–20 Hz, from IRIS. Probabilities: QuakeXNet on the same station, smoothed as in detection (data/label_rules/assoc_example.json).\n"
          "QuakeXNet was trained with the onset 5–40 s into the window.")
fig.savefig(f"{OUT}/2_blast_windows.png"); plt.close(fig)

# ---------- 2c: start vs peak ----------
D = pd.DataFrame(X["dets"]); M = X["modes"]
stas = ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Why group by peak time instead of start time", "Same blast, same detections. Left: grouped by when each detection started (v1). Right: by when it peaked.")
for j, (mode, key, ttl) in enumerate([("start", "ts", "Group by START time (v1, 120 s)"), ("peak", "tp", "Group by PEAK time (v2, 60 s)")]):
    a = fig.add_axes([0.07 + j * 0.47, 0.33, 0.41, 0.48]); m = M[mode]; ch = {int(k) for k in m["chosen"]}
    a.axvspan(15, 60, color=SHAKE, lw=0, zorder=0); a.axvspan(m["lo"], m["hi"], color="#e9eef7" if mode == "start" else "#e6f6ef", lw=0, zorder=0)
    for i, s_ in enumerate(stas):
        for r in D[D.sta == s_].itertuples():
            x = getattr(r, key)
            if x < -260 or x > 240: continue
            on = r.id in ch
            a.plot(x, i, "o" if key == "ts" else "D", ms=9 if on else 6, color=COL[r.cls], mec=INK if on else "none", mew=1.4, alpha=1 if on else 0.35)
    a.set_yticks(range(len(stas)), stas, fontsize=10.5); a.invert_yaxis(); a.set_xlim(-260, 240); a.grid(axis="y", visible=False)
    a.set_xlabel(f"detection {'start' if key == 'ts' else 'peak'} time, s from origin", fontsize=12); a.set_title(ttl, loc="left", fontsize=14, color=INK, fontweight="bold")
    s3 = dict(zip(["eq", "px", "su"], m["sums"])); lab = max(s3, key=s3.get)
    a.text(0.98, 0.02, f"→ '{lab}'   (votes: su {s3['su']:.1f} · px {s3['px']:.1f} · eq {s3['eq']:.1f})", transform=a.transAxes, ha="right", va="bottom", fontsize=12.5, color=COL[lab], fontweight="bold",
           bbox=dict(fc="#ffffff", ec=AX, boxstyle="round,pad=0.3"))
t = fig.add_axes([0.07, 0.035, 0.9, 0.2]); t.axis("off")
t.text(0, 1.0, "Why peaks work better", fontsize=14.5, fontweight="bold", color=INK, va="top")
t.text(0, 0.78, "• The early su detections start close to the real ones, so start-time grouping keeps them;\n   they peak before the blast is centred, so peak grouping leaves them out.\n"
                "• A peak is when the event sits where the model was trained to see it, so peaks of one event line up across stations and a 60 s group is enough.\n"
                "• On 3,205 PNSN events (origin-blind): macro F1 0.862 (start) → 0.879 (peak) → 0.893 (peak + SNR); blasts called su 26% → 17%.", fontsize=11.8, color=INK2, va="top", linespacing=1.5)
fig.text(0.97, 0.012, "Big markers: the detection each grouping kept per station (the strongest). Shaded: grouping window; yellow: blast at Rainier.", ha="right", fontsize=10.5, color=MUTED)
fig.savefig(f"{OUT}/2c_start_vs_peak.png"); plt.close(fig)
print("ok")
