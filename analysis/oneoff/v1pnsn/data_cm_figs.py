import json, hashlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch5_new_model"; D = "/data/wsd01/ak287/quakexnet_retrain/"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; V3, V4, BAD = "#9a9993", "#eda100", "#d03b3b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")

# ---------- data ----------
ev = pd.read_csv(D + "events.csv"); ev["src"] = "PNWML"; es = pd.read_csv(D + "esec.csv"); es["src"] = "ESEC"
ev = pd.concat([ev, es], ignore_index=True); ev = ev[ev.status == "ok"]
ev["year"] = pd.to_datetime(ev.onset, utc=True, format="mixed").dt.year
ev["sta"] = [s if isinstance(s, str) else t for s, t in zip(ev.station_code, ev.station)]
sp = lambda k, y: "test" if y >= 2021 else ("val" if int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 100 < 15 else "train")
ev["split"] = [sp(e, y) for e, y in zip(ev.event_id, ev.year)]
RA = {"RCM","RCS","STAR","OBSR","PR04","PR05","PARA","LON","LO2","GTWY","SIFT","CRBN","FMW","RER","UWFH","PANH","VALT","ARAT","EMER","TABR","TAHO","WOW","LEAR","MILK"}
ev["rai"] = ev.sta.isin(RA)
nz = pd.read_csv(D + "noise.csv"); nz["split"] = [sp(r, int(r[:4])) for r in nz.trace_start_time]; ncount = nz.split.value_counts()

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The data the new model was trained and tested on", "PNWML: analyst-reviewed Pacific Northwest events, one 280 s recording per event and station; split by event, test by year")
# timeline bar
a = fig.add_axes([0.07, 0.69, 0.88, 0.1]); a.set_xlim(2001.5, 2023); a.set_ylim(0, 1); a.axis("off")
a.add_patch(Rectangle((2002, 0.35), 19, 0.4, color="#e8e7e1", lw=0)); a.add_patch(Rectangle((2021, 0.35), 2, 0.4, color=INK, lw=0))
a.text(2011.5, 0.55, "2002 – 2020  →  train (85% of events)  +  validation (15%, picked at random by event)", ha="center", va="center", fontsize=13, color=INK)
a.text(2022, 0.55, "test", ha="center", va="center", fontsize=13, color="white", fontweight="bold"); a.text(2022, 1.0, "2021–22", ha="center", va="bottom", fontsize=11.5, color=INK, fontweight="bold")
for y in (2002, 2010, 2021, 2023): a.text(y, 0.12, str(y), ha="center", fontsize=11, color=MUTED)
# table
t = fig.add_axes([0.05, 0.08, 0.58, 0.56]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
cx = [0.0, 0.3, 0.53, 0.76]; t.text(cx[0], 0.97, "recordings", fontsize=12, color=MUTED, va="top"); t.text(cx[0], 0.915, "(events · stations below)", fontsize=10, color=MUTED, va="top")
for x, s in zip(cx[1:], ["train", "validation", "test"]): t.text(x, 0.97, s, fontsize=14, fontweight="bold", color=INK, va="top")
lab = {"eq": "earthquakes", "px": "explosions (blasts)", "su": "surface events"}
for i, c in enumerate(["eq", "px", "su"]):
    y = 0.8 - i * 0.2; t.add_patch(Rectangle((0, y - 0.075), 0.018, 0.12, color=COL[c], lw=0)); t.text(0.03, y, lab[c], fontsize=14, color=INK, va="center")
    for x, s in zip(cx[1:], ["train", "val", "test"]):
        g = ev[(ev.split == s) & (ev.cls == c)]
        t.text(x, y + 0.025, f"{len(g):,}", fontsize=17, fontweight="bold", color=INK, va="center")
        t.text(x, y - 0.045, f"{g.event_id.nunique():,} ev · {g.sta.nunique()} sta", fontsize=10.5, color=INK2, va="center")
y = 0.2; t.add_patch(Rectangle((0, y - 0.075), 0.018, 0.12, color=V3, lw=0)); t.text(0.03, y, "noise", fontsize=14, color=INK, va="center")
for x, s in zip(cx[1:], ["train", "val", "test"]): t.text(x, y, f"{ncount[s]:,}", fontsize=17, fontweight="bold", color=INK, va="center")
t.plot([0, 0.98], [0.89, 0.89], color=GRID, lw=1)
# notes
n = fig.add_axes([0.66, 0.08, 0.32, 0.56]); n.axis("off")
n.text(0, 0.97, "How the test is run", fontsize=15, fontweight="bold", color=INK, va="top")
n.text(0, 0.88, "Each test recording is cut 25 times,\nonset from −30 s to +90 s in the\n100 s window → 151,762 windows.\nCoda-only windows that faded below\n10 dB over noise count as 'noise'.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
n.text(0, 0.56, "Keep in mind", fontsize=15, fontweight="bold", color=INK, va="top")
ts = ev[(ev.split == "test") & (ev.cls == "su")]
n.text(0, 0.47, f"• Only {len(ts)} surface-event recordings\n  ({ts.event_id.nunique()} events), all 2021;\n  {ts.rai.mean():.0%} at Rainier stations.\n• Few summit events and no blast-free\n  summit days, so the summit damage\n  is diluted here.\n• v3 may have trained on some test\n  events; v4 never saw them.",
       fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "eq / px: PNWML ComCat picks; su: PNWML 'exotic' picks + 345 ESEC recordings (global landslide catalog). Noise: PNWML noise traces, same year rule.\n"
          "Same split for every version (v4–v13); v13 adds 3,098 summit surface events to train. src/retrain/train.py, build_dataset.py.")
fig.savefig(f"{OUT}/0_data.png"); plt.close(fig)

# ---------- confusion ----------
E = json.load(open(f"{R0}/models/quakexnet_v4/eval/eval.json")); CLS = ["eq", "px", "no", "su"]; order = [0, 1, 3, 2]
names = ["earthquake", "explosion", "surface", "noise"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Old vs new model on the held-out test set", "Rows = true class, columns = model's call; each row adds to 100%. 151,762 windows, onset at all 25 positions")
cmap = plt.get_cmap("Blues")
for k, (key, ttl, x0) in enumerate((("v3", "old model (v3)", 0.1), ("new", "retrained (v4)", 0.415))):
    M = np.array(E["results"][key]["confusion"])[np.ix_(order, order)]; P = M / M.sum(1, keepdims=True)
    a = fig.add_axes([x0, 0.17, 0.27, 0.6]); a.imshow(P, cmap=cmap, vmin=0, vmax=1.15)
    for i in range(4):
        for j in range(4):
            a.text(j, i - 0.08, f"{100 * P[i, j]:.0f}%", ha="center", va="center", fontsize=16 if i == j else 14, fontweight="bold" if i == j else None, color="white" if P[i, j] > 0.55 else INK)
            a.text(j, i + 0.25, f"{M[i, j]:,}", ha="center", va="center", fontsize=8.5, color="white" if P[i, j] > 0.55 else MUTED)
    a.set_xticks(range(4), ["earth-\nquake", "explo-\nsion", "surface", "noise"], fontsize=11.5); a.set_yticks(range(4), names if k == 0 else [""] * 4, fontsize=11.5)
    a.xaxis.tick_top(); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]
    a.set_title(ttl, fontsize=15, fontweight="bold", color=INK, pad=34)
    if k == 0: a.set_ylabel("true class", fontsize=12)
    a.set_xlabel("model's call", fontsize=12)
    if key == "new": a.add_patch(Rectangle((0.5, 1.5), 1, 1, fill=False, ec=BAD, lw=3))
    if key == "v3": a.add_patch(Rectangle((1.5, 0.5), 1, 1, fill=False, ec=BAD, lw=3))
t = fig.add_axes([0.72, 0.17, 0.27, 0.6]); t.axis("off")
Pn = lambda key: (lambda M: M / M.sum(1, keepdims=True))(np.array(E["results"][key]["confusion"]))
o, n = Pn("v3"), Pn("new")
t.text(0, 1.0, "What changed", fontsize=15, fontweight="bold", color=INK, va="top")
rows = [("explosions right", o[1, 1], n[1, 1]), ("explosions → surface", o[1, 3], n[1, 3]), ("earthquakes right", o[0, 0], n[0, 0]), ("surface → explosion", o[3, 1], n[3, 1])]
for i, (lab, a_, b_) in enumerate(rows):
    y = 0.88 - i * 0.17; bad = i == 3
    t.text(0, y, lab, fontsize=12.5, color=INK2, va="top")
    t.text(0, y - 0.055, f"{100 * a_:.0f}%  →  {100 * b_:.0f}%", fontsize=21, fontweight="bold", color=BAD if bad else INK, va="top")
t.text(0, 0.17, "The blast problem is fixed, but\nmore surface events become\nexplosions: the first sign of\nwhat broke the summit.", fontsize=12.5, color=BAD, fontweight="bold", va="top", linespacing=1.4)
foot(fig, f"Macro F1 {E['results']['v3']['all']['macro_f1']:.2f} → {E['results']['new']['all']['macro_f1']:.2f}. True 'noise' = {E['meta']['n_noise']:,} noise recordings + coda-only windows below 10 dB.\n"
          "Counts are windows, not events (25 per recording). models/quakexnet_v4/eval/eval.json.")
fig.savefig(f"{OUT}/1b_confusion.png"); plt.close(fig)
print("ok")
