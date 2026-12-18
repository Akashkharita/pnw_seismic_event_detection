# Draft fragment of a slide-figure builder (slides are not in git); not runnable on its own.


# ---------------------------------------------------------------- v2 -> v3 explainer slides (0a-0c)
CORE = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.OBSR", "UW.RER", "CC.PANH", "UW.LON", "UW.FMW"]
ADD = ["CC.MILD", "CC.PARA", "CC.COPP", "CC.PR05", "CC.RUSH", "CC.PR04", "CC.OPCH", "CC.LONR"]
SUMMIT = (46.8528, -121.7604)


def _v2_v3_years():
    v2 = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_onset", "stations"])
    v2["yr"] = pd.to_datetime(v2.t_onset, utc=True, format="ISO8601").dt.year
    n2 = v2.assign(s=v2.stations.str.split(",")).explode("s").groupby("yr").s.nunique()
    v3 = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["onset_utc", "label", "tier", "stations"])
    v3["yr"] = pd.to_datetime(v3.onset_utc, format="ISO8601").dt.year
    n3 = v3.assign(s=v3.stations.str.split(",")).explode("s").groupby("yr").s.nunique()
    su = v3[v3.label == "su"].groupby(["yr", "tier"]).size().unstack().fillna(0)
    return n2, n3, su


def slide_why(n2, n3):
    f = fig_("Why v3: v2 grew with the network and its boxes caught almost anything",
             "v2 used every station that detected; a 60-s association box could hold noise, or two events. Wes asked for a fixed Rainier network.", eb="CATALOG V2 → V3")
    ax = f.add_axes([0.06, 0.15, 0.40, 0.58])
    yr = n2.index.to_numpy()
    ax.plot(yr, n2.to_numpy(), color=OLD, lw=2.5, marker="o", ms=6, label="v2: stations that detected")
    ax.plot(n3.index, n3.to_numpy(), color=NEW, lw=2.5, marker="o", ms=6, label="v3: chosen sites in use (16 at most)")
    ax.axhline(8, color=TA, lw=2, ls="--"); ax.text(2010.1, 8.6, "v3 core 8: the same sites 2010-2025", color=TA, fontsize=10.5, fontweight="bold")
    ax.text(yr[-1], n2.iloc[-1] + 1.2, f"{n2.iloc[-1]}", ha="center", color=INK2, fontsize=10.5)
    ax.set_ylim(0, 37); ax.set_xticks(range(2010, 2026, 3)); ax.set_ylabel("stations")
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=False, fontsize=10.5)
    ttl(ax, "Stations behind the catalog, per year")
    ax2 = f.add_axes([0.58, 0.15, 0.38, 0.58])
    lab = ["v2-style boxes\n(33 stations)", "v3 events\n(16 stations, ≥ 5 share the onset)"]
    ev = [3998, 374]; got = [84, 78]; ch = [65, 3]
    x = np.arange(2)
    ax2.bar(x - 0.18, got, 0.34, color=[OLD, NEW], edgecolor=BG, lw=2)
    ax2.bar(x + 0.18, ch, 0.34, color="#e8e6df", edgecolor=AX, lw=1, hatch="//")
    ax2.errorbar([-0.18 + 0.36], [65], yerr=[[5], [5]], color=INK2, capsize=4, lw=1)
    for xi, g, c, e in zip(x, got, ch, ev):
        ax2.text(xi - 0.18, g + 1.5, f"{g}/84", ha="center", fontsize=11, fontweight="bold", color=INK)
        ax2.text(xi + 0.18, c + 1.5 + (5 if xi == 0 else 0), "60-70" if xi == 0 else f"{c}", ha="center", fontsize=11, color=INK2)
        ax2.text(xi, -15, f"{e:,} events in the week", ha="center", fontsize=10.5, color=MUTED)
    ax2.set_xticks(x, lab, fontsize=11); ax2.set_ylim(0, 100); ax2.set_ylabel("Wes's 84 labelled events")
    ax2.bar(np.nan, 0, color=NEW, label="caught"); ax2.bar(np.nan, 0, color="#e8e6df", edgecolor=AX, hatch="//", label="caught by chance (times shifted)")
    ax2.legend(loc="upper right", frameon=False, fontsize=10); ax2.yaxis.grid(True, color=GRID, lw=0.8); ax2.set_axisbelow(True)
    ttl(ax2, "Test week 13-19 Nov 2026 against Wes's hand labels")
    foot(f, "Left: distinct stations among the events of each year (v2 final catalog, v3 catalog). Right: v2 boxes covered ~88% of the week, so 60-70 of Wes's 84 fall in one by chance;\n"
            "v3 catches 78/84 with ~3 by chance (helicorder week rerun on the 16 v3 stations).")
    f.savefig(f"{OUT}/0a_why_v3.png"); plt.close(f)


def slide_changed():
    T = pd.read_csv("/data/wsd01/ak287/stations/station_table.csv")
    f = fig_("What changed from v2 to v3", "Fixed Rainier network, one event per onset, a measured onset time, and a quality tier on every event.", eb="CATALOG V2 → V3")
    ax = f.add_axes([0.02, 0.08, 0.36, 0.72]); k = np.cos(np.radians(SUMMIT[0]))
    for d in (5, 10, 20):
        th = np.linspace(0, 2 * np.pi, 200); ax.plot(d / 111.19 / k * np.cos(th) + SUMMIT[1], d / 111.19 * np.sin(th) + SUMMIT[0], color=GRID, lw=1)
        ax.text(SUMMIT[1] + d / 111.19 / k * 0.71, SUMMIT[0] + d / 111.19 * 0.71, f"{d} km", fontsize=8.5, color=MUTED)
    for r in T.itertuples():
        if r.ns in CORE:
            ax.scatter(r.lon, r.lat, s=110, marker="^", color=TA, edgecolor="white", zorder=4)
            ax.text(r.lon, r.lat + 0.012, r.Station, ha="center", fontsize=8.5, color=TA, fontweight="bold")
        elif r.ns in ADD:
            ax.scatter(r.lon, r.lat, s=85, marker="^", color=TB, edgecolor="white", zorder=4)
            ax.text(r.lon, r.lat + 0.012, f"{r.Station} ({str(r.start)[:4]})", ha="center", fontsize=7.5, color=INK2)
        else:
            ax.scatter(r.lon, r.lat, s=45, marker="x" if r.road else "^", color=OLD, facecolor="none" if not r.road else OLD, zorder=3, lw=1.2)
    ax.scatter(*SUMMIT[::-1], marker="*", s=260, color=AMB, edgecolor=INK, lw=0.6, zorder=5)
    ax.set_aspect(1 / k); ax.set_xlim(SUMMIT[1] - 0.30, SUMMIT[1] + 0.30); ax.set_ylim(SUMMIT[0] - 0.21, SUMMIT[0] + 0.21); ax.axis("off")
    for m, c, lab in [("^", TA, "core 8 (2010-2025)"), ("^", TB, "added 8 (install year)"), ("^", OLD, "v2 only, dropped"), ("x", OLD, "road site, dropped")]:
        ax.scatter([], [], marker=m, color=c, s=60, label=lab, facecolor="none" if c == OLD and m == "^" else c)
    ax.legend(loc="lower left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, -0.04))
    ttl(ax, "v3 network: 16 sites within 20 km")
    rows = [("Stations", "every station that detected:\n41 over the years, 10 → 33", "16 chosen sites ≤ 20 km, even around the\nvolcano; road sites and GNOB out; LON on HH"),
            ("One event =", "a 60-s association box with\n≥ 3 station votes (could hold 2)", "one onset shared by stations within 15 s;\nthe window with the most stations wins"),
            ("Event time", "detector time - 25 s\n(PNSN su: +1.9 s, IQR 9 s)", "measured onset of the transients\n(PNSN su: -0.2 s, IQR 4 s)"),
            ("Labels", "QuakeXNet + stage 2\non 30 stations", "same models, stage 2 refit on the 16\n(held-out F1 0.944 → 0.935)"),
            ("Quality", "one confidence score", "tier A / B / C by stations sharing the onset;\nweaker groups in a separate tier-D file"),
            ("Size", "1.55 M events (su 1.07 M)", "558 k events (su 448 k)\n+ 673 k tier-D groups")]
    x0, w0, w1 = 0.42, 0.13, 0.205
    f.text(x0 + w0, 0.80, "v2 (final catalog)", fontsize=12.5, fontweight="bold", color=INK2)
    f.text(x0 + w0 + w1 + 0.01, 0.80, "v3", fontsize=12.5, fontweight="bold", color=NEW)
    for i, (h, a, b) in enumerate(rows):
        y = 0.715 - i * 0.112
        f.text(x0, y, h, fontsize=12, fontweight="bold", color=INK, va="center")
        f.text(x0 + w0, y, a, fontsize=10.5, color=INK2, va="center", linespacing=1.3)
        f.text(x0 + w0 + w1 + 0.01, y, b, fontsize=10.5, color=INK, va="center", linespacing=1.3)
        f.add_artist(plt.Line2D([x0, 0.975], [y - 0.056, y - 0.056], color=GRID, lw=1, transform=f.transFigure))
    foot(f, "Station choice by install length, night noise (1-3, 3-8 Hz) and azimuth gap (core 8: ≤ 67°), with Wes Thelen (23-24 Nov 2026). Onset window: 'best15'.")
    f.savefig(f"{OUT}/0b_what_changed.png"); plt.close(f)


def slide_tiers(su):
    f = fig_("Tiers say how many stations saw the same onset",
             "Tier A uses only the core 8, so it means the same thing in 2010 and 2025; B grows with the added sites.", eb="CATALOG V2 → V3")
    cards = [("A", TA, "≥ 5 of the core 8", "75,555 events · su 81%"), ("B", TB, "≥ 5 of the 16 (not A)", "55,428 events · su 78%"),
             ("C", TC, "3-4 of the 16", "427,253 events · su 81%"), ("D", "#e8e6df", "fewer, or scattered onsets", "673,398 groups · separate file")]
    for i, (t, c, rule, n) in enumerate(cards):
        y = 0.71 - i * 0.155
        f.add_artist(plt.Rectangle((0.035, y - 0.055), 0.05, 0.11, color=c, transform=f.transFigure))
        f.text(0.06, y, t, fontsize=24, fontweight="bold", color="white" if t in "AB" else INK, ha="center", va="center")
        f.text(0.10, y + 0.022, rule, fontsize=13, fontweight="bold", color=INK, va="center")
        f.text(0.10, y - 0.025, n, fontsize=11, color=INK2, va="center")
    ax = f.add_axes([0.40, 0.13, 0.57, 0.66])
    yr = su.index.to_numpy(); bot = np.zeros(len(yr))
    for t, c in zip("ABC", [TA, TB, TC]):
        v = su.get(t, pd.Series(0, index=su.index)).to_numpy()
        ax.bar(yr, v / 1000, bottom=bot / 1000, color=c, edgecolor=BG, lw=1.5, width=0.8, label=f"tier {t}")
        bot += v
    ax.set_ylabel("v3 su per year (thousands)"); ax.set_xticks(range(2010, 2026, 3))
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(loc="upper left", frameon=False, fontsize=10.5, ncol=3)
    ax.annotate("added sites →\ntier B appears", xy=(2018, (su.loc[2018, "A"] + su.loc[2018, "B"] / 2) / 1000), xytext=(2014.6, 44), fontsize=10, color=INK2,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("core station outages\n(STAR 2016, 2018-19)", xy=(2016, 16), xytext=(2015.2, 37), fontsize=10, color=INK2, arrowprops=dict(arrowstyle="->", color=MUTED))
    ttl(ax, "v3 su per year, by tier")
    foot(f, "Shares: label mix within each tier. Tier A counts still dip when a core station is down (all 8 healthy on 33% of days), so trends use tier A per healthy-core day.")
    f.savefig(f"{OUT}/0c_tiers.png"); plt.close(f)
