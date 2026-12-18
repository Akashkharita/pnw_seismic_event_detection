# Draft fragment of a slide-figure builder (slides are not in git); not runnable on its own.


# ---------------------------------------------------------------- the v3 onset rule, step by step on the 0c group (0d1-0d6)
def _example():
    """the 17 Nov 2026 group of 0c: member stations, detection peaks, envelopes and picks (event_split, best, TAU 15)."""
    import glob
    sys.path.insert(0, f"{R0}/src/stations"); sys.path.insert(0, f"{R0}/src")
    import event_split as ES, associate_catalog as A
    ES.MODE, ES.TAU = "best", 15.0
    HE, W2_ = "/data/wsd01/ak287/helicorder/env", "/data/wsd01/ak287/helicorder_sel"
    d = pd.concat([A._read(x) for x in glob.glob(f"{W2_}/det/2026/*_20261117_*_events.csv")])
    g = A.assoc(d); C = pd.read_csv(f"{W2_}/catalog_split/events.csv")
    gid = int(C[(C.t_first >= "2026-11-17 10:43") & (C.t_first < "2026-11-17 10:45")].parent.iloc[0])
    r = pd.read_csv(f"{W2_}/catalog/events.csv").set_index("event_id").loc[gid]; stas = r.stations.split(",")
    t1, tl = pd.Timestamp(r.t_first).timestamp(), pd.Timestamp(r.t_last).timestamp()
    cid = g[(g.tp == g.tp[(g.tp >= t1 - 0.5) & (g.tp <= t1 + 0.5)].iloc[0])].cid.iloc[0]
    G = A.one_vote(g[g.cid == cid]).set_index("sta"); anc = G.tp.min()
    a, b = t1 - ES.PRE_S, tl + ES.POST_S
    order = sorted(stas, key=lambda s_: G.tp.get(s_, 1e20))
    env, pk = {}, {}
    for s_ in order:
        e = []
        for day in sorted({pd.Timestamp(x, unit="s").strftime("%Y%m%d") for x in (a - ES.NOISE_S, b + 30)}):
            z = np.load(f"{HE}/2026/{s_}_{day}.npz"); e.append((float(z["e0"]), z["lms"].astype(float)))
        tt = np.concatenate([e0 + np.arange(len(l)) for e0, l in e]); ll = np.concatenate([l for _, l in e])
        nz = np.median(ll[(tt >= a - ES.NOISE_S) & (tt < a)]); env[s_] = (tt - anc, 10 * (ll - nz))
        pk[s_] = [(t - anc, db) for t, db in ES.picks(HE, s_, a, b)]
    subs = ES.split_group((gid, stas, a, b, HE))
    return dict(ES=ES, order=order, env=env, pk=pk, G=G, anc=anc, a=a - anc, b=b - anc, t=pd.Timestamp(r.t).timestamp() - anc,
                first=t1 - anc, last=tl - anc, subs=subs, gid=gid)


def _rounds(X):
    """repeat event_split's best-window search on the picks: per round, the station count of a TAU window started at every
    unused pick, and the chosen window."""
    tau = X["ES"].TAU
    P = sorted((t, db, s_) for s_ in X["order"] for t, db in X["pk"][s_]); used = [False] * len(P); out = []
    while True:
        cand = []
        for i, (t0, _, _) in enumerate(P):
            if used[i]:
                continue
            best = {}
            for j in range(i, len(P)):
                t, db, s_ = P[j]
                if t - t0 > tau:
                    break
                if not used[j] and (s_ not in best or db > best[s_][1]):
                    best[s_] = (t, db, j)
            cand.append((t0, len(best), sum(v[1] for v in best.values()), best))
        if not cand:
            break
        top = max(cand, key=lambda c: (c[1], c[2]))
        out.append(dict(cand=cand, top=top, used=[P[i] for i in range(len(P)) if used[i]], keep=top[1] >= X["ES"].MIN_STA))
        if top[1] < X["ES"].MIN_STA:
            break
        for t, db, j in top[3].values():
            used[j] = True
    return out


XL = (-160, 180)


def _traces(ax, X, dim=False, picks=False, used=(), chosen=None, color=NEW):
    o = X["order"]
    for i, s_ in enumerate(o):
        y = len(o) - 1 - i; tt, db = X["env"][s_]; m = (tt >= XL[0]) & (tt <= XL[1])
        v = y + np.clip(db[m], 0, 40) / 40 * 0.85
        ax.fill_between(tt[m], y, v, color=OLD, alpha=0.22 if dim else 0.35, lw=0); ax.plot(tt[m], v, color=MUTED if dim else INK2, lw=0.8)
        ax.text(XL[0] - 3, y + 0.25, s_.split(".")[1], ha="right", va="center", fontsize=10.5, color=INK)
        if picks:
            for t, d_ in X["pk"][s_]:
                u = (t, d_, s_) in used; c_ = chosen.get(s_) if chosen else None
                col = MUTED if u else (color if c_ and abs(c_[0] - t) < 0.5 else INK)
                ax.plot([t, t], [y - 0.05, y + 0.8], color=col, lw=2.2, alpha=0.45 if u else 1)
                if not u:
                    ax.text(t + 1.2, y + 0.72, f"{d_:.0f} dB", fontsize=7.5, color=INK2)
        if picks and not X["pk"][s_]:
            ax.text(XL[1] - 2, y + 0.3, "no pick", ha="right", fontsize=9, color=BAD)
    ax.set_xlim(*XL); ax.set_ylim(-0.4, len(o) + 0.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds after the group's first detection peak (17 Nov 2026 10:43:30 UTC)")


def _steps_text(f, items, y0=0.78):
    for i, (h, s_) in enumerate(items):
        y = y0 - i * 0.2
        f.text(0.705, y, h, fontsize=12.5, fontweight="bold", color=INK, va="top")
        f.text(0.705, y - 0.035, s_, fontsize=11, color=INK2, va="top", linespacing=1.35)


def _sfig(k, title, sub):
    return fig_(f"Step {k}: {title}", sub, eb=f"HOW V3 FINDS EVENTS · STEP {k} OF 6")


def step_slides():
    X = _example(); R = _rounds(X); ES = X["ES"]; o = X["order"]; n = len(o)
    AX = [0.09, 0.13, 0.58, 0.66]
    # 1 the v2 group
    f = _sfig(1, "start from the v2 group", "v2 put 8 stations in one group. Its detection peaks (●) scatter over 70 s; the v2 event time is their median.")
    ax = f.add_axes(AX); _traces(ax, X)
    for i, s_ in enumerate(o):
        ax.plot(X["G"].tp[s_] - X["anc"], n - 1 - i + 0.3, "o", ms=8, color=INK, mec=BG, mew=1.2, zorder=5)
    for x, lab in [(X["first"], "first peak"), (X["last"], "last peak")]:
        ax.axvline(x, color=INK, lw=1, ls=(0, (3, 2))); ax.text(x, n + 0.15, lab, ha="center", fontsize=10, color=INK)
    ax.axvline(X["t"], color=AMB, lw=2); ax.text(X["t"], n - 0.35, "v2 time\n(median)", ha="center", fontsize=10, color="#9a6a00", fontweight="bold")
    _steps_text(f, [("What v3 takes from v2", "only which stations are in the group\nand where to look in time"),
                    ("What v3 does not take", "the v2 time: a peak is the centre of the\nbest 100-s detector window, not an arrival"),
                    ("Grey traces", "1-s envelope (1-20 Hz) of each station,\nin dB over its own noise")])
    foot(f, "Detector: QuakeXNet scores 100-s windows every 10 s per station; ● = centre of the station's highest-probability window. v2 grouping: W 60 s + GAP 20 s (previous slide).")
    f.savefig(f"{OUT}/0d1_v2_group.png"); plt.close(f)
    # 2 search window
    f = _sfig(2, "look from 30 s before the first peak to 100 s after the last",
              "Inside this window v3 searches every member station for signals; the 120 s before it set each station's noise level.")
    ax = f.add_axes(AX); _traces(ax, X)
    ax.axvspan(X["a"], X["b"], color=NEW, alpha=0.10, lw=0); ax.axvspan(X["a"] - ES.NOISE_S, X["a"], facecolor="none", edgecolor=AX, hatch="///", lw=0)
    for x in (X["first"], X["last"]):
        ax.axvline(x, color=INK, lw=1, ls=(0, (3, 2)))
    ax.text((X["a"] + X["b"]) / 2, n + 0.15, f"search window: first peak - 30 s  →  last peak + 100 s  ({X['b'] - X['a']:.0f} s)", ha="center", fontsize=10.5, color=NEW, fontweight="bold")
    ax.text(X["a"] - ES.NOISE_S / 2, n + 0.15, "noise: 120 s", ha="center", fontsize=10.5, color=INK2)
    _steps_text(f, [("Why 30 s before", "a detection peak comes after the real\nonset; the onset can be up to ~30 s earlier"),
                    ("Why 100 s after", "the last station's peak can still sit at\nthe start of a long surface event"),
                    ("Noise level", "median envelope of each station in the\n120 s before the window")])
    foot(f, "event_split.py: PRE_S 30, POST_S 100, NOISE_S 120.")
    f.savefig(f"{OUT}/0d2_search_window.png"); plt.close(f)
    # 3 picks
    f = _sfig(3, "find where each station's signal starts (picks)",
              "A pick = the first second of a burst that rises 6 dB above that station's noise. Each station can have several picks, or none.")
    ax = f.add_axes(AX); _traces(ax, X, picks=True)
    ax.axvspan(X["a"], X["b"], color=NEW, alpha=0.06, lw=0)
    _steps_text(f, [("A burst counts if", "≥ 2 s above noise + 6 dB (dips ≤ 5 s are\nbridged), peak ≥ 10 dB over noise"),
                    ("Keep the strong ones", "within 12 dB of the station's largest\nburst; at most 4 per station"),
                    ("Here", f"{sum(len(v) for v in X['pk'].values())} picks on 7 stations; RER has none\n(its 'detection' had no clear signal)")])
    foot(f, "event_split.py picks(): ON_DB 6, MIN_RUN_S 2, GAP_S 5, MIN_DB 10, REL_DB 12, MAX_PER_STA 4. Labels: peak of each burst over noise.")
    f.savefig(f"{OUT}/0d3_picks.png"); plt.close(f)
    # 4 every pick as a window start
    r0 = R[0]
    f = _sfig(4, "try every pick as the start of a 15-s window",
              "All picks of all stations go into one time-sorted list. For each, count the stations with a pick in the next 15 s (one per station).")
    ax = f.add_axes([0.09, 0.42, 0.58, 0.40]); _traces(ax, X, picks=True, chosen={s_: v for s_, v in r0["top"][3].items()})
    t0 = r0["top"][0]; ax.axvspan(t0, t0 + ES.TAU, color=NEW, alpha=0.18, lw=0); ax.set_xlabel("")
    bx = f.add_axes([0.09, 0.13, 0.58, 0.22], sharex=ax)
    ts = [c[0] for c in r0["cand"]]; ns = [c[1] for c in r0["cand"]]
    bx.vlines(ts, 0, ns, color=OLD, lw=2); bx.scatter(ts, ns, s=40, color=[NEW if abs(t - t0) < 0.5 else OLD for t in ts], zorder=3)
    bx.axhline(ES.MIN_STA, color=BAD, lw=1, ls="--"); bx.text(XL[0] + 2, ES.MIN_STA + 0.2, "≥ 3 stations needed", color=BAD, fontsize=9.5)
    bx.annotate(f"best: {r0['top'][1]} stations", xy=(t0, r0["top"][1]), xytext=(t0 + 22, r0["top"][1] - 0.3), fontsize=10.5, color=NEW, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NEW))
    bx.set_ylim(0, 7.5); bx.set_ylabel("stations in\nthe 15 s"); bx.yaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True)
    bx.set_xlabel("pick time = window start (s after 10:43:30 UTC)")
    _steps_text(f, [("Any station's pick can start", "the window; v3 does not wait for one\nreference station"),
                    ("Why 15 s", "a source near Rainier reaches all 16\nstations within ~13 s (S at 3 km/s,\n40-km network)"),
                    ("Winner", f"the window starting at {t0:+.0f} s catches\n{r0['top'][1]} stations (ties: louder picks win)")])
    foot(f, "One pick per station per window (the loudest). event_split.py --mode best, TAU 15 s.")
    f.savefig(f"{OUT}/0d4_every_pick.png"); plt.close(f)
    # 5 keep, remove, repeat
    f = _sfig(5, "keep the best window as an event, remove its picks, repeat",
              "Round 2 runs on the picks that are left. It stops when no 15-s window has 3 stations.")
    cols = [NEW, EQ]
    ax = f.add_axes([0.09, 0.42, 0.58, 0.40]); used = set()
    for rr in R:
        if rr["keep"]:
            used |= {(t, db, s_) for s_, (t, db, j) in rr["top"][3].items()}
    _traces(ax, X, picks=True, used=())
    for k_, (rr, c) in enumerate(zip([r for r in R if r["keep"]], cols)):
        t0 = rr["top"][0]; ax.axvspan(t0, t0 + ES.TAU, color=c, alpha=0.2, lw=0)
        for s_, (t, db, j) in rr["top"][3].items():
            y = n - 1 - o.index(s_); ax.plot([t, t], [y - 0.05, y + 0.8], color=c, lw=3)
        ax.text(t0 + 0.5, n + 0.1, f"event {'AB'[k_]}: {rr['top'][1]} stations\n(round {k_ + 1})", color=c, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("")
    bx = f.add_axes([0.09, 0.13, 0.58, 0.22], sharex=ax)
    for k_, rr in enumerate(R[:3]):
        ts = [c_[0] for c_ in rr["cand"]]; ns = [c_[1] for c_ in rr["cand"]]
        c = cols[k_] if k_ < 2 and rr["keep"] else MUTED
        bx.plot(ts, ns, "o", ms=6 - k_, color=c, alpha=0.85, label=f"round {k_ + 1}: best {rr['top'][1]}" + ("" if rr["keep"] else " → stop"))
    bx.axhline(ES.MIN_STA, color=BAD, lw=1, ls="--")
    bx.set_ylim(0, 7.5); bx.set_ylabel("stations in\nthe 15 s"); bx.yaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True)
    bx.legend(loc="upper left", frameon=False, fontsize=9.5, ncol=3); bx.set_xlabel("pick time = window start (s after 10:43:30 UTC)")
    A_, B_ = [r for r in R if r["keep"]][:2]
    _steps_text(f, [("Round 1", f"window at {A_['top'][0]:+.0f} s, {A_['top'][1]} stations → event A;\nits picks are now used"),
                    ("Round 2", f"window at {B_['top'][0]:+.0f} s, {B_['top'][1]} stations → event B"),
                    ("Round 3", f"best window has {R[2]['top'][1] if len(R) > 2 else 0} stations < 3 → stop;\nleft-over picks (e.g. late bursts) are dropped"),
                    ("Event time", "the earliest pick in its window\n(A: +43 s, B: -6 s)")], y0=0.80)
    foot(f, "STAR has two picks near event B (-5 s and +7 s); only its louder one (+7 s) joins B, the other is left over. Events are numbered by size, not time.")
    f.savefig(f"{OUT}/0d5_repeat.png"); plt.close(f)
    # 6 duplicates
    f = _sfig(6, "merge duplicates: close in time AND sharing stations",
              "Two events count as one if their onsets are ≤ 15 s apart and they share at least half of the smaller one's stations.")
    cases = [("merged", 8, ["RCS", "RCM", "STAR", "OBSR", "MILD"], ["RCS", "RCM", "STAR", "PARA"], "8 s apart, share 3 of 4\n→ one event (keep the larger)"),
             ("kept apart", 8, ["RCS", "RCM", "STAR", "OBSR", "MILD"], ["LON", "FMW", "PANH", "PR04"], "8 s apart, share 0 of 4\n→ two events (different stations)"),
             ("kept apart", 49, ["RCS", "RCM", "STAR", "MILD", "COPP", "PARA"], ["RCS", "RCM", "STAR", "MILD", "OBSR"], "this example: 49 s apart\n→ two events (A and B)")]
    allst = ["RCS", "RCM", "STAR", "OBSR", "MILD", "COPP", "PARA", "LON", "FMW", "PANH", "PR04"]
    for k_, (verdict, dt, s1, s2, cap) in enumerate(cases):
        ax = f.add_axes([0.05 + k_ * 0.32, 0.2, 0.27, 0.55])
        for i, s_ in enumerate(allst):
            y = len(allst) - 1 - i; ax.text(-3, y, s_, ha="right", va="center", fontsize=9.5, color=INK2)
            ax.axhline(y, color=GRID, lw=0.6, zorder=0)
            if s_ in s1:
                ax.plot(0, y, "o", ms=10, color=NEW)
            if s_ in s2:
                ax.plot(dt, y, "o", ms=10, color=EQ)
        ax.axvspan(0, 15, color=AMB, alpha=0.12, lw=0); ax.text(7.5, len(allst) - 0.2, "15 s", ha="center", fontsize=9.5, color="#9a6a00")
        ax.set_xlim(-12, max(dt, 15) + 10); ax.set_ylim(-1.2, len(allst) + 0.3); ax.set_yticks([]); ax.set_xticks([0, dt] if dt != 0 else [0])
        for s_ in ("left", "right", "top"):
            ax.spines[s_].set_visible(False)
        ax.set_xlabel("onset (s)"); ax.set_title(verdict, loc="left", fontsize=13, fontweight="bold", color=BAD if verdict == "merged" else OK)
        ax.text(0.0, -0.17, cap, transform=ax.transAxes, fontsize=11, color=INK, va="top")
    foot(f, "split_catalog.py: DUP_S 15, DUP_SHARE 0.5 (the second case is two different sources heard by different stations). First two panels are sketches; the third is the 17 Nov group.")
    f.savefig(f"{OUT}/0d6_duplicates.png"); plt.close(f)
