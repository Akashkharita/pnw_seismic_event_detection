# Draft fragment of a slide-figure builder (slides are not in git); not runnable on its own.


def slide_onset_fix():
    """the v3 rule (event_split, best window, TAU 15) on the same group as 0c_box_example."""
    import glob
    sys.path.insert(0, f"{R0}/src/stations"); sys.path.insert(0, f"{R0}/src")
    import event_split as ES, associate_catalog as A
    ES.MODE, ES.TAU = "best", 15.0
    HE, W2_ = "/data/wsd01/ak287/helicorder/env", "/data/wsd01/ak287/helicorder_sel"
    d = pd.concat([A._read(x) for x in glob.glob(f"{W2_}/det/2026/*_20261117_*_events.csv")])
    g = A.assoc(d); C = pd.read_csv(f"{W2_}/catalog_split/events.csv")
    gid = int(C[(C.t_first >= "2026-11-17 10:43") & (C.t_first < "2026-11-17 10:45")].parent.iloc[0])
    E = pd.read_csv(f"{W2_}/catalog/events.csv").set_index("event_id"); r = E.loc[gid]; stas = r.stations.split(",")
    t1 = pd.Timestamp(r.t_first).timestamp(); tl = pd.Timestamp(r.t_last).timestamp()
    cid = g[(g.tp == g.tp[(g.tp >= t1 - 0.5) & (g.tp <= t1 + 0.5)].iloc[0])].cid.iloc[0]
    G = A.one_vote(g[g.cid == cid]); anc = G.tp.min()
    a, b = t1 - ES.PRE_S, tl + ES.POST_S
    subs = sorted(ES.split_group((gid, stas, a, b, HE)), key=lambda x: x["onset"])
    f = fig_("Why v3 (4): one event = one onset that the stations share within 15 s",
             "Same 17 Nov group: v3 finds where each station's signal starts, then looks for onsets that line up. Here: two events, not one.", eb="CATALOG V2 → V3")
    ax = f.add_axes([0.1, 0.13, 0.53, 0.63])
    order = sorted(stas, key=lambda s_: G.set_index("sta").tp.get(s_, 1e20))
    cols = ["#2a78d6", "#eb6834", "#1baf7a"]
    for i, s_ in enumerate(order):
        e = []
        for day in sorted({pd.Timestamp(x, unit="s").strftime("%Y%m%d") for x in (a - ES.NOISE_S, anc + 200)}):
            z = np.load(f"{HE}/2026/{s_}_{day}.npz"); e.append((float(z["e0"]), z["lms"].astype(float)))
        tt = np.concatenate([e0 + np.arange(len(l)) for e0, l in e]); ll = np.concatenate([l for _, l in e])
        nz = np.median(ll[(tt >= a - ES.NOISE_S) & (tt < a)]); m = (tt >= anc - 40) & (tt <= anc + 130)
        y = len(order) - 1 - i; db = 10 * (ll[m] - nz)
        ax.fill_between(tt[m] - anc, y, y + np.clip(db, 0, 40) / 40 * 0.85, color=OLD, alpha=0.35, lw=0)
        ax.plot(tt[m] - anc, y + np.clip(db, 0, 40) / 40 * 0.85, color=INK2, lw=0.8)
        ax.text(-37, y + 0.2, s_.split(".")[1], ha="right", va="center", fontsize=10.5)
        for p_t, p_db in ES.picks(HE, s_, a, b):
            if anc - 40 <= p_t <= anc + 130:
                ax.plot([p_t - anc] * 2, [y - 0.05, y + 0.8], color=INK, lw=2)
    for j, sr in enumerate(subs):
        c = cols[j % 3]; x0 = sr["onset"] - anc; core = set(sr["stations"].split(","))
        ax.axvspan(x0, x0 + ES.TAU, color=c, alpha=0.18, lw=0)
        for i, s_ in enumerate(order):
            if s_ in core:
                ax.plot(x0 + ES.TAU + 1.5, len(order) - 1 - i + 0.35, "o", ms=7, color=c)
        ax.text(x0 + 0.5, len(order) - 0.05, f"event {j + 1}\n{sr['n_core']} stations", color=c, fontsize=10.5, fontweight="bold", va="bottom")
    ax.set_xlim(-40, 130); ax.set_ylim(-0.4, len(order) + 0.85); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds after 17 Nov 2026 10:43:30 UTC (same axis as the previous slide)")
    ttl(ax, "Envelope over each station's noise · | = onset of a transient · shaded = 15-s window · ● = station in the event")
    t = f.add_axes([0.67, 0.13, 0.31, 0.63]); t.axis("off")
    steps = ["Noise level: each station's median envelope\nin the 2 minutes before.",
             "Transient: ≥ 2 s at 6 dB above noise (dips of\n≤ 5 s bridged), peak ≥ 10 dB. Its first second\nis the station's onset ( | ).",
             "Why 15 s: a source near Rainier reaches all\n16 stations within ~13 s (S at 3 km/s over the\n40-km network). Onsets further apart than\nthat cannot be one source.",
             "Slide a 15-s window to where it catches the\nmost stations (one onset each) → event 1.\nRepeat on the unused onsets → event 2.\nKeep a window if ≥ 3 stations share it.",
             "Event time = first onset in the window;\nits station count sets the tier (A/B/C)."]
    for i, s_ in enumerate(steps):
        t.text(0, 1 - i * 0.2, f"{i + 1}", fontsize=13, fontweight="bold", color=AMB, va="top")
        t.text(0.07, 1 - i * 0.2, s_, fontsize=10.5, color=INK, va="top", linespacing=1.3)
    foot(f, "src/stations/event_split.py (mode 'best', TAU 15 s, ON_DB 6, MIN_DB 10, REL_DB 12, GAP_S 5); duplicates ≤ 15 s apart sharing half their stations are merged (split_catalog.py).\n"
            "Envelopes: 1 s mean square, 1-20 Hz vertical (envelope_pass.py). 17-station week run, as on the previous slide.")
    f.savefig(f"{OUT}/0d_onset_fix.png"); plt.close(f)
