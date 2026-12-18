# Draft fragment of a slide-figure builder (slides are not in git); not runnable on its own.


# ---------------------------------------------------------------- why v3, in detail (0a-0d)
WEEK = "/data/wsd01/ak287/helicorder_sel"
DROP = {"TABR": "same cluster as RER", "ARAT": "same cluster as COPP", "LO2": "same site as LON (Wes: LON)", "SIFT": "same cluster as PR05",
        "LONE": "replaced by LONR", "RVC": "same cluster as PR04, ended 2021", "GOBB": "ran 2022 only", "GNOB": "noisy ridge (Wes)", "SR41": "ran 2015-18 only"}


def slide_network(n2):
    v2 = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_onset", "n_sta"])
    v2["yr"] = pd.to_datetime(v2.t_onset, utc=True, format="ISO8601").dt.year
    q = v2.groupby("yr").n_sta.quantile([0.25, 0.5, 0.75]).unstack()
    f = fig_("Why v3 (1): the v2 network tripled, so v2 events are not comparable across years",
             "v2 used every station that detected. A '5-station event' meant a large share of the network in 2010 and a small one in 2025.", eb="CATALOG V2 → V3")
    ax = f.add_axes([0.06, 0.15, 0.40, 0.60])
    ax.plot(n2.index, n2.to_numpy(), color=OLD, lw=2.5, marker="o", ms=6, label="v2: stations that detected")
    ax.axhline(8, color=TA, lw=2, ls="--"); ax.text(2010.1, 8.7, "v3 core 8: same sites 2010-2025", color=TA, fontsize=10.5, fontweight="bold")
    ax.axhline(16, color=NEW, lw=1.5, ls=":"); ax.text(2010.1, 16.7, "v3: 16 sites at most", color=NEW, fontsize=10.5)
    for y_, t_ in [(2017, "PR01-05\n(2016-17)"), (2020, "PARA, OPCH,\nKAUT, GTWY..."), (2022, "MILD, COPP,\nTAVI, WOW..."), (2025, "LONR, CRYS,\nSUNT")]:
        ax.annotate(t_, xy=(y_, n2.loc[y_]), xytext=(y_ - 0.3, n2.loc[y_] + 5), fontsize=8.5, color=MUTED, ha="right", arrowprops=dict(arrowstyle="-", color=AX))
    ax.set_ylim(0, 42); ax.set_xticks(range(2010, 2026, 3)); ax.set_ylabel("distinct stations in the year's events")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    ttl(ax, "Stations behind the v2 catalog")
    ax2 = f.add_axes([0.56, 0.15, 0.40, 0.60])
    ax2.fill_between(q.index, q[0.25], q[0.75], color=OLD, alpha=0.35, lw=0, label="middle half of events")
    ax2.plot(q.index, q[0.5], color=INK2, lw=2.5, marker="o", ms=6, label="median event")
    ax2.set_ylim(0, 30); ax2.set_xticks(range(2010, 2026, 3)); ax2.set_ylabel("stations per v2 event")
    ax2.yaxis.grid(True, color=GRID, lw=0.8); ax2.set_axisbelow(True); ax2.legend(loc="upper left", frameon=False, fontsize=10.5)
    ttl(ax2, "Stations in a typical v2 event: 8 → 20")
    foot(f, "v2 final catalog (1.55 M events). Any cut on station count, any detection threshold and any yearly count then shifts with the network, not with the volcano.")
    f.savefig(f"{OUT}/0a_network_grew.png"); plt.close(f)


def slide_stations():
    T = pd.read_csv("/data/wsd01/ak287/stations/station_table.csv")
    f = fig_("Why v3 (2): 16 stations, chosen to see Rainier evenly for 15 years",
             "Rules agreed with Wes Thelen: within 20 km, no road sites, one station per cluster, quiet and long-running; the core 8 run 2010-2025.", eb="CATALOG V2 → V3")
    ax = f.add_axes([0.01, 0.06, 0.45, 0.76]); k = np.cos(np.radians(SUMMIT[0]))
    for d in (5, 10, 20):
        th = np.linspace(0, 2 * np.pi, 200); ax.plot(d / 111.19 / k * np.cos(th) + SUMMIT[1], d / 111.19 * np.sin(th) + SUMMIT[0], color=GRID, lw=1)
        a_ = np.radians(100); ax.text(SUMMIT[1] + d / 111.19 / k * np.cos(a_), SUMMIT[0] + d / 111.19 * np.sin(a_), f"{d} km", fontsize=8.5, color=MUTED, ha="center", va="bottom")
    for r in T.itertuples():
        if r.ns in CORE + ADD:
            c = TA if r.ns in CORE else TB
            ax.plot([SUMMIT[1], r.lon], [SUMMIT[0], r.lat], color=c, lw=0.6, alpha=0.35, zorder=1)
            ax.scatter(r.lon, r.lat, s=120 if r.ns in CORE else 90, marker="^", color=c, edgecolor="white", zorder=4)
            dx, dy, ha = OFF.get(r.Station, (0, 0.013, "center"))
            ax.text(r.lon + dx, r.lat + dy, r.Station + ("" if r.ns in CORE else f" ({str(r.start)[:4]})"), ha=ha, va="center",
                    fontsize=8.5 if r.ns in CORE else 7.5, color=TA if r.ns in CORE else INK2, fontweight="bold" if r.ns in CORE else "normal")
        elif r.road:
            ax.scatter(r.lon, r.lat, s=40, marker="x", color=BAD, lw=1.4, zorder=3)
        elif r.d_km > 20:
            ax.scatter(r.lon, r.lat, s=35, marker="^", facecolor="none", edgecolor=OLD, lw=1, zorder=3)
        else:
            ax.scatter(r.lon, r.lat, s=45, marker="^", color=OLD, zorder=3)
            ax.text(r.lon + 0.008, r.lat - 0.010, f"{r.Station}: {DROP.get(r.Station, '')}", fontsize=6.8, color=MUTED, ha="left", va="center")
    ax.scatter(*SUMMIT[::-1], marker="*", s=260, color=AMB, edgecolor=INK, lw=0.6, zorder=5)
    ax.set_aspect(1 / k); ax.set_xlim(SUMMIT[1] - 0.32, SUMMIT[1] + 0.32); ax.set_ylim(SUMMIT[0] - 0.24, SUMMIT[0] + 0.23); ax.axis("off")
    for m, c, fc, lab in [("^", TA, TA, "core 8"), ("^", TB, TB, "added 8 (install year)"), ("^", OLD, OLD, "dropped, within 20 km"),
                          ("x", BAD, BAD, "dropped, road site"), ("^", OLD, "none", "dropped, beyond 20 km")]:
        ax.scatter([], [], marker=m, color=c, facecolor=fc, s=55, label=lab)
    ax.legend(loc="lower left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, -0.02))
    # funnel
    fx = f.add_axes([0.53, 0.50, 0.44, 0.30])
    steps = [("sites within 25 km in v2", 39), ("within 20 km (Rainier only)", 29), ("no road sites (traffic, 3-8 Hz)", 25),
             ("one per cluster (even azimuths)", 18), ("drop noisy GNOB, short-lived SR41", 16)]
    for i, (lab, n) in enumerate(steps):
        y = len(steps) - 1 - i
        fx.barh(y, n, color=NEW if i == len(steps) - 1 else OLD, height=0.7, edgecolor=BG)
        fx.text(n + 0.6, y, f"{n}", va="center", fontsize=11, fontweight="bold", color=INK)
        fx.text(-0.8, y, lab, va="center", ha="right", fontsize=10.5, color=INK2)
    fx.set_xlim(0, 45); fx.axis("off"); ttl(fx, "                                         How 39 sites became 16")
    # timeline
    tx = f.add_axes([0.53, 0.09, 0.44, 0.33])
    rows = [r for r in T.itertuples() if r.ns in CORE + ADD]
    rows = sorted(rows, key=lambda r: (r.ns not in CORE, str(r.start)))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i; s0 = max(pd.Timestamp(r.start).year + pd.Timestamp(r.start).dayofyear / 366, 2010)
        tx.barh(y, 2026 - s0, left=s0, color=TA if r.ns in CORE else TB, height=0.7)
        tx.text(2009.8, y, r.Station, ha="right", va="center", fontsize=8, color=INK2)
    tx.set_xlim(2010, 2026); tx.set_yticks([]); tx.set_xticks(range(2010, 2027, 3)); tx.spines["left"].set_visible(False)
    ttl(tx, "Installed (bars run to 2025; outages not shown)")
    foot(f, "Noise: night PSD 1-3 and 3-8 Hz per site (station_table.csv). Core-8 azimuth gaps ≤ 67°. LON preferred over the co-located LO2 (Wes); GNOB sits on an exposed ridge above a cliff (Wes, 24 Nov).")
    f.savefig(f"{OUT}/0b_station_choice.png"); plt.close(f)


def slide_box_example():
    """the old association window on a real group, drawn by wes_feedback/make_slides.slide_window."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("wf", f"{R0}/dashboard/book/figures/wes_feedback/make_slides.py")
    wf = importlib.util.module_from_spec(spec); spec.loader.exec_module(wf)
    base = wf.fig_; wf.fig_ = lambda title, sub, eb=None: base("Why v3 (3): a v2 event was every detection peak within 80 s",
                                                                  "Real example, 17 Nov 2026: the box joined 8 stations into one 'event', but the envelopes hold two events ~50 s apart.", "CATALOG V2 → V3")
    wf.OUT = OUT; wf.slide_window()
    os.replace(f"{OUT}/01b_old_80s_window.png", f"{OUT}/0c_box_example.png")


def slide_box_problems():
    G = pd.read_csv(f"{WEEK}/catalog16/events.csv"); S = pd.read_csv(f"{WEEK}/catalog_split16/events.csv")
    G["n_sub"] = G.event_id.map(S.groupby("parent").size()).fillna(0)
    H = pd.read_csv("/data/wsd01/ak287/helicorder/catalog/events.csv")
    a = pd.to_datetime(H.t_first, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    b = pd.to_datetime(H.t_last, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    wl = pd.read_csv(f"{R0}/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"]); wl = wl[wl.Subnet == "Rainier"]
    WT = (wl["Signal Start (UTC)"].dt.tz_localize("UTC").astype("int64") / 1e9).to_numpy()
    WT = WT[(WT >= pd.Timestamp("2026-11-13", tz="UTC").timestamp()) & (WT < pd.Timestamp("2026-11-20", tz="UTC").timestamp())]
    v2 = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_onset"]).sample(200000, random_state=0)
    v3 = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["onset_utc"]).sample(200000, random_state=0)
    f = fig_("Why v3 (4): what the v2 box got wrong, measured",
             "One test week (13-19 Nov 2026) with Wes Thelen's 84 hand-labelled Rainier events, plus the full catalogs.", eb="CATALOG V2 → V3")
    # 1 few-station boxes
    ax = f.add_axes([0.06, 0.17, 0.26, 0.55]); bins = [(3, 4), (5, 7), (8, 9), (10, 99)]; sh, nn = [], []
    for lo, hi in bins:
        m = (H.n_sta >= lo) & (H.n_sta <= hi)
        sh.append(np.mean([np.any((WT >= x - 20) & (WT <= y + 40)) for x, y in zip(a[m], b[m])])); nn.append(int(m.sum()))
    x = np.arange(4); ax.bar(x, np.array(sh) * 100, color=[OLD, OLD, OLD, NEW], width=0.65, edgecolor=BG)
    for xi, s_, n_ in zip(x, sh, nn):
        ax.text(xi, s_ * 100 + 0.5, f"{s_ * 100:.1f}%", ha="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(xi, -3.2, f"{n_:,} boxes", ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(x, ["3-4", "5-7", "8-9", "≥ 10"]); ax.set_xlabel("\nstations in the box", labelpad=8); ax.set_ylim(0, 23)
    ax.set_ylabel("boxes holding one of Wes's events"); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ttl(ax, "1  Most boxes are not events")
    ax.text(0, 21.5, f"{(H.n_sta <= 7).mean() * 100:.0f}% of boxes have ≤ 7 stations;\nthey hold 20 of the 3,371 → mostly noise", fontsize=9.5, color=INK2, va="top")
    # 2 two events per box
    ax = f.add_axes([0.39, 0.17, 0.26, 0.55]); ks = [3, 5, 8]
    parts = [[(G[G.n_sta >= k_].n_sub == j).mean() if j < 2 else (G[G.n_sta >= k_].n_sub >= 2).mean() for j in (0, 1, 2)] for k_ in ks]
    cols = ["#e8e6df", NEW, EQ]; labs = ["no shared onset (noise)", "one event", "two or more events"]
    for i, p in enumerate(parts):
        left = 0
        for j, (v, c) in enumerate(zip(p, cols)):
            ax.barh(i, v * 100, left=left, color=c, height=0.62, edgecolor=BG, label=labs[j] if i == 0 else None)
            if v > 0.06:
                ax.text(left + v * 50, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK if j == 0 else "white")
            left += v * 100
        ax.text(101, i, f"n = {int((G.n_sta >= ks[i]).sum()):,}", va="center", fontsize=9, color=MUTED)
    ax.set_yticks(range(3), [f"≥ {k_} stations" for k_ in ks]); ax.set_xlim(0, 100); ax.set_xlabel("share of v2-rule boxes (16 stations)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9, ncol=1)
    ttl(ax, "2  Big boxes often hold two events")
    ax.title.set_position((0, 1.22))
    # 3 time grid
    ax = f.add_axes([0.72, 0.17, 0.25, 0.55])
    s2 = pd.to_datetime(v2.t_onset, utc=True, format="ISO8601"); s3 = pd.to_datetime(v3.onset_utc, format="ISO8601", utc=True)
    r2 = (s2.dt.second % 10 + s2.dt.microsecond / 1e6).to_numpy(); r3 = (s3.dt.second % 10 + s3.dt.microsecond / 1e6).to_numpy()
    bb = np.arange(0, 10.01, 1)
    ax.hist(r2, bb, color=OLD, alpha=0.8, weights=np.full(len(r2), 100 / len(r2)), label="v2 event time")
    ax.hist(r3, bb, histtype="step", color=NEW, lw=2.5, weights=np.full(len(r3), 100 / len(r3)), label="v3 onset")
    ax.set_xlabel("seconds past the last 10-s mark"); ax.set_ylabel("% of events"); ax.set_ylim(0, 105)
    ax.text(1.2, 96, f"{(r2 < 1).mean() * 100:.0f}% of v2 times sit\non a 10-s mark", fontsize=10, color=INK2, va="top")
    ax.legend(loc="center right", frameon=False, fontsize=10); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ttl(ax, "3  v2 time = detector window time")
    foot(f, "1: v2 rule (association W60 + GAP 20) on all 33 stations; a box holds a Wes event if his start time falls in [first peak - 20 s, last peak + 40 s]. "
            "2: v2 rule on the 16 v3 stations;\nevents = onset clusters (≥ 3 stations within 12 s) found by event_split. 3: 200k random events each. Not shown: ~8 in 100 v2 events were split into two boxes ('ghosts'), patched by a merge step.")
    f.savefig(f"{OUT}/0d_box_problems.png"); plt.close(f)
