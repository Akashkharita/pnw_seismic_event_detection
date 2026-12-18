exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch10_head.py").read())
import json
d = json.load(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/v1v2.json"))
V1C, GOOD, WORSE = "#a9a8a2", COL["px"], BAD
rows = [("Finding PNSN events", None, None, None),
        ("surface events found", d["v1"]["su"]["found"], d["v2"]["su"]["found"], None),
        ("earthquakes found", d["v1"]["eq"]["found"], d["v2"]["eq"]["found"], None),
        ("explosions found", d["v1"]["px"]["found"], d["v2"]["px"]["found"], None),
        ("Right label (of those found)", None, None, None),
        ("surface events", d["v1"]["su"]["right"], d["v2"]["su"]["right"], None),
        ("earthquakes", d["v1"]["eq"]["right"], d["v2"]["eq"]["right"], None),
        ("explosions", d["v1"]["px"]["right"], d["v2"]["px"]["right"], None),
        ("Is the explosion list real?", None, None, None),
        ("our explosions in working hours", d["work"]["v1"], d["work"]["v2"], d["work"]["pnsn"]),
        ("Location", None, None, None),
        ("surface events located", 0.156, (lambda c: c)(0.454), None)]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "First catalog (v1) vs final catalog", "Same PNSN events (2010–25, Rainier region), same chance-corrected matching for both")
a = fig.add_axes([0.3, 0.13, 0.4, 0.65]); n = len(rows); y = 0
for lab_, v1v, v2v, ref in rows:
    yy = n - 1 - y
    if v1v is None:
        a.text(-0.02, yy - 0.05, lab_.upper(), fontsize=10.5, fontweight="bold", color=AMB, ha="right", va="center", transform=a.get_yaxis_transform())
    else:
        col = GOOD if v2v >= v1v else WORSE
        a.plot([v1v, v2v], [yy, yy], color=col, lw=3, solid_capstyle="round", zorder=2)
        a.scatter([v1v], [yy], s=90, color=V1C, zorder=3, ec="white"); a.scatter([v2v], [yy], s=120, color=col, zorder=4, ec="white")
        a.text(-0.02, yy, lab_, fontsize=11.5, color=INK, ha="right", va="center", transform=a.get_yaxis_transform())
        lo, hi = sorted([v1v, v2v]); off = 0.025
        a.text(lo - off, yy, f"{(v1v if v1v == lo else v2v):.0%}", ha="right", va="center", fontsize=10.5, color=V1C if v1v == lo else col, fontweight="bold")
        a.text(hi + off, yy, f"{(v2v if v2v == hi else v1v):.0%}", ha="left", va="center", fontsize=10.5, color=col if v2v == hi else V1C, fontweight="bold")
        if ref is not None: a.plot([ref, ref], [yy - 0.35, yy + 0.35], color=INK, lw=1.5); a.text(ref, yy + 0.45, "PNSN blasts", ha="center", fontsize=9, color=INK2)
    y += 1
a.set_xlim(0, 1.08); a.set_ylim(-0.7, n - 0.3); a.set_yticks([]); a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}"); a.set_xticks([0, 0.25, 0.5, 0.75, 1])
a.spines["left"].set_visible(False); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.tick_params(labelsize=10)
fig.text(0.3, 0.8, "● v1", fontsize=12, color=V1C, fontweight="bold"); fig.text(0.35, 0.8, "● final, better", fontsize=12, color=GOOD, fontweight="bold"); fig.text(0.47, 0.8, "● final, worse", fontsize=12, color=WORSE, fontweight="bold")
# right: big numbers
tiles = [(f"{d['v1_px']:,} → {d['v2_px']:,}", "events labelled explosion", "v1's were mostly small surface\nevents and noise"),
         ("10.4 → 1.1", "extra 'ghost' events per 100\nPNSN events (held-out test)", "the same event split in two"),
         ("−48 s → ~0 s", "event time vs PNSN arrival", "v1 stored the window start")]
for k, (big, what, why) in enumerate(tiles):
    y0 = 0.6 - k * 0.22; box(fig, 0.75, y0, 0.22, 0.19, TINT)
    fig.text(0.76, y0 + 0.15, big, fontsize=17, fontweight="bold", color=GOOD, va="center")
    fig.text(0.76, y0 + 0.1, what, fontsize=10.5, color=INK, va="top", linespacing=1.3); fig.text(0.76, y0 + 0.045, why, fontsize=9.5, color=INK2, va="top", linespacing=1.3)
fig.text(0.04, 0.02, "One step back: PNSN blasts labelled explosion fall 82% → 67%; the blast clean-up sends doubtful ones to noise or surface.\nIn return the explosion list is real (94% in working hours, like PNSN's 97%).", fontsize=10.5, color=WORSE, va="bottom", linespacing=1.4)
fig.savefig(f"{OUT}/9_v1_vs_final.png"); plt.close(fig)
