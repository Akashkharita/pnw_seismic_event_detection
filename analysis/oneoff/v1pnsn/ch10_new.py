exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch10_head.py").read())
full = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet")
r = full[full.id == "v2_873042"].iloc[0]
# ---------------- 1: pipeline, figure-first ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "From 16 years of data to one catalog", "Every UW/CC station within 22 km of the summit, 2010–2025")
tiles = [("94,240", "station-days\nread", None), ("10.56 M", "single-station\ndetections", None), ("1.55 M", "events\n(≥ 3 stations)", None),
         ("5 labels", "per event", "bar"), ("45%", "of surface events\nlocated (486 k)", None), ("99.9%", "with a\nmagnitude", None)]
steps = ["Data", "Detect", "Associate", "Label", "Locate", "Size"]
for k, (big, small, kind) in enumerate(tiles):
    x0 = 0.04 + k * 0.16; box(fig, x0, 0.36, 0.14, 0.4, TINT if k < 3 else "#eaf1fb")
    fig.text(x0 + 0.07, 0.72, steps[k], fontsize=13, color=AMB, fontweight="bold", ha="center", va="top")
    if kind is None:
        fig.text(x0 + 0.07, 0.6, big, fontsize=24, fontweight="bold", color=INK, ha="center", va="center")
        fig.text(x0 + 0.07, 0.47, small, fontsize=12, color=INK2, ha="center", va="center", linespacing=1.3)
    else:
        a = fig.add_axes([x0 + 0.03, 0.4, 0.095, 0.27]); a.set_zorder(5); a.patch.set_alpha(0)
        order = ["su", "eq", "noise", "far_eq", "px"]; v = np.array([cnt[k_] for k_ in order])
        a.barh(range(5)[::-1], v, color=[COL[k_] for k_ in order], height=0.7); a.set_xscale("log"); a.set_xlim(800, 3e6)
        a.set_yticks(range(5)[::-1]); a.set_yticklabels(["su", "eq", "noise", "far eq", "px"], fontsize=10.5); a.set_xticks([])
        for sp in ["bottom", "left"]: a.spines[sp].set_visible(False)
        a.tick_params(length=0)
        for i, val in zip(range(5)[::-1], v): a.text(val * 1.15, i, f"{val:,}" if val < 1e5 else f"{val / 1e6:.2f} M", va="center", fontsize=9.5)
    if k < 5: arrow(fig, (x0 + 0.14, 0.56), (x0 + 0.16, 0.56))
fig.text(0.04, 0.22, "Checked against three independent catalogs (PNSN analysts, USGS ComCat, ESEC): next slides.", fontsize=12.5, color=INK, va="top")
fig.text(0.04, 0.15, "Output: one row per event, 53 columns.", fontsize=12.5, color=INK2, va="top")
foot(fig, "/data/wsd01/ak287/final/catalog.parquet (+ csv.gz). Code: src/daily_detection_gpu.py, associate_catalog.py, retrain/, locate/, magnitude/, catalog/final_catalog.py.")
fig.savefig(f"{OUT}/1_pipeline.png"); plt.close(fig)

# ---------------- columns ----------------
def fmt(v, col):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    if col in ("t_onset", "t_catalog"): return pd.Timestamp(v).strftime("%m-%d %H:%M:%S")
    if col == "stations": return v.split(",")[0] + ", … (20)"
    if col == "network_era": return v.split(":")[0]
    if col == "loc_methods": return v.replace("env_onset", "env").replace("enveloc", "ENVL")
    if isinstance(v, (bool, np.bool_)): return str(bool(v))
    if isinstance(v, float): return f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.4f}"
    return str(v)
G = {
 "Time": ("#52514e", [("id", "event id"), ("t_onset", "first detection, any station"), ("t_catalog", "association time, ~25–40 s later"),
                       ("day", "UTC day"), ("local_hour", "Pacific hour (blast check)"), ("weekday", "0 = Monday (blast check)")]),
 "Label": (COL["su"], [("label", "su, eq, px, noise or far_eq"), ("p_su", "classifier probability: surface"), ("p_eq", "… earthquake"), ("p_px", "… explosion"),
                       ("conf", "highest probability"), ("margin", "highest − second highest"), ("label_uncertain", "margin < 0.5"),
                       ("p_blast", "blast score (px candidates only)"), ("far_quake", "distant-earthquake flag"), ("lf_pct", "LF-likeness percentile (big su)"),
                       ("in_training", "event was in QuakeXNet training")]),
 "Detection": ("#8a6d1f", [("n_sta", "stations in the classifier features"), ("n_det", "stations associated into the event"), ("n_snr10", "stations with SNR ≥ 10 dB"),
                       ("stations", "the associated stations"), ("top_station", "station with the highest SNR"),
                       ("top_station_d_summit_km", "summit dist. of 3 loudest (weighted)*")]),
 "Location": ("#2f8f8f", [("lat", "latitude (su and px only)"), ("lon", "longitude"), ("loc_method", "onset_median, else a4"), ("loc_n_methods", "methods in the median"),
                       ("loc_methods", "which methods"), ("loc_spread_km", "how far apart they are"), ("u50_km", "50% error radius"), ("u90_km", "90% error radius (calibrated)"),
                       ("gap_deg", "azimuthal gap"), ("loc_n_sta", "stations in the a4 location"), ("d_summit_km", "distance from the summit"),
                       ("azimuth_deg", "direction from the summit"), ("sector", "summit, NE, E, S, SW, W, N or far")]),
 "Magnitude": (COL["eq"], [("M", "local magnitude"), ("M_unc", "its uncertainty"), ("n_mag", "stations behind M"),
                       ("mag_loc_basis", "location: ComCat, ours or summit"), ("mag_r_near_km", "nearest station used (km)"),
                       ("S", "old size index (reference only)"), ("la_LO2", "log₁₀ peak velocity at LO2"), ("snr_LO2_db", "SNR at LO2")]),
 "Match": (COL["far_eq"], [("pnsn_evid", "matched PNSN analyst event"), ("pnsn_type", "its PNSN type"), ("comcat_id", "matched ComCat event"),
                       ("comcat_mag", "its magnitude"), ("comcat_magtype", "its magnitude type")]),
 "Flags": (BAD, [("network_era", "network stage (adds 2017/20/22)"), ("lo2_hum_day", "LO2 had 1–2 Hz noise that day"),
                       ("rcs_degraded", "RCS month with poor agreement"), ("trend_usable", "in the stable RCS+LO2 count")]),
}
def table(fig, x0, y0, groups, dy=0.0265):
    y = y0
    for g in groups:
        col, rows = G[g]
        fig.text(x0, y, g.upper(), fontsize=11.5, fontweight="bold", color=col, va="center"); y -= dy * 1.05
        for name, mean in rows:
            fig.text(x0 + 0.005, y, name, fontsize=10.5, family="DejaVu Sans Mono", color=INK, va="center")
            fig.text(x0 + 0.17, y, fmt(r[name], name), fontsize=10, color=COL["su"], va="center")
            fig.text(x0 + 0.285, y, mean, fontsize=10.5, color=INK2, va="center"); y -= dy
        y -= dy * 0.45
for k, (title, left, right) in enumerate([("The catalog's 53 columns (1 of 2)", ["Time", "Detection"], ["Label"]),
                                          ("The catalog's 53 columns (2 of 2)", ["Location", "Match"], ["Magnitude", "Flags"])]):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    head(fig, title, "One row per event. Blue: the values for the example surface event of 2021-03-06 12:00 UTC (— = empty for this event)")
    for x0 in (0.03, 0.515):
        fig.text(x0 + 0.005, 0.78, "column", fontsize=10, color=MUTED); fig.text(x0 + 0.17, 0.78, "example", fontsize=10, color=MUTED); fig.text(x0 + 0.285, 0.78, "meaning", fontsize=10, color=MUTED)
        fig.lines.append(plt.Line2D([x0, x0 + 0.46], [0.77, 0.77], transform=fig.transFigure, color=AX, lw=1))
    table(fig, 0.03, 0.745, left); table(fig, 0.515, 0.745, right)
    if k == 0:
        fig.text(0.515, 0.2, "* The name says 'top station', but the value is the amplitude-\n  weighted summit distance of the 3 loudest stations\n  (README wording to be fixed).", fontsize=10.5, color=BAD, va="top", linespacing=1.4)
    foot(fig, "/data/wsd01/ak287/final/catalog.parquet; every column is described in data/catalog/README.md.")
    fig.savefig(f"{OUT}/1{'ab'[k]}_columns.png"); plt.close(fig)
print("ok")
