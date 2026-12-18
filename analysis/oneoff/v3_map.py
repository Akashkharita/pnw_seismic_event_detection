# Draft fragment of a slide-figure builder (slides are not in git); not runnable on its own.


# ---------------------------------------------------------------- where PNSN events were found / missed (map slides)
def _dem(lat0, lat1, lon0, lon1, z):
    """AWS terrain tiles (terrarium) over a lon/lat box at zoom z, cached; returns elevation (m) and its lon/lat extent."""
    import io, math, requests
    from PIL import Image
    n = 2 ** z
    tx = lambda lon: (lon + 180) / 360 * n
    ty = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    x0, x1, y0, y1 = int(tx(lon0)), int(tx(lon1)), int(ty(lat1)), int(ty(lat0))
    p = f"{VV.V}/dem_z{z}_{x0}_{x1}_{y0}_{y1}.npy"
    if os.path.exists(p):
        H = np.load(p)
    else:
        H = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                a = np.asarray(Image.open(io.BytesIO(requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{ix}/{iy}.png", timeout=60).content)).convert("RGB"), np.float64)
                H[(iy - y0) * 256:(iy - y0 + 1) * 256, (ix - x0) * 256:(ix - x0 + 1) * 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        np.save(p, H)
    lon = lambda x: x / n * 360 - 180
    lat = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return H, (lon(x0), lon(x1 + 1), lat(y1 + 1), lat(y0))


def _relief(ax, H, ext, lims):
    from matplotlib.colors import LightSource
    rgb = LightSource(azdeg=315, altdeg=40).shade(np.clip(H, 0, 4400), cmap=plt.get_cmap("Greys_r"), vert_exag=0.05, blend_mode="soft", vmin=-1500, vmax=5500)
    ax.imshow(rgb, extent=ext, origin="upper", alpha=0.55, zorder=0, interpolation="bilinear")
    ax.set_xlim(*lims[:2]); ax.set_ylim(*lims[2:]); ax.set_aspect(1 / np.cos(np.radians(46.85)))
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def _events_on_map(ax, D, ring_km, lab):
    k = np.cos(np.radians(SUMMIT[0]))
    for d in ring_km:
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(d / 111.19 / k * np.cos(th) + SUMMIT[1], d / 111.19 * np.sin(th) + SUMMIT[0], color="white", lw=1.2, alpha=0.9, zorder=1)
        ax.text(SUMMIT[1], SUMMIT[0] + d / 111.19, f"{d} km", fontsize=8.5, color=INK2, ha="center", va="bottom", zorder=6)
    sz = lambda m: 6 + 14 * np.clip(m.fillna(0) + 0.5, 0, 3)
    ok, wrong, miss = D[D.state == "right"], D[D.state == "wrong"], D[D.state == "missed"]
    ax.scatter(ok.lon, ok.lat, s=sz(ok.mag), color=NEW, alpha=0.35, lw=0, zorder=2, label=f"found, labelled {lab}  ({len(ok):,})")
    ax.scatter(wrong.lon, wrong.lat, s=sz(wrong.mag), color=AMB, edgecolor=INK, lw=0.4, zorder=4, label=f"found, other label  ({len(wrong):,})")
    ax.scatter(miss.lon, miss.lat, s=sz(miss.mag) * 1.3, marker="x", color=BAD, lw=1.4, zorder=5, label=f"missed  ({len(miss):,})")
    T = pd.read_csv("/data/wsd01/ak287/stations/station_table.csv"); T = T[T.ns.isin(CORE + ADD)]
    ax.scatter(T.lon, T.lat, marker="^", s=70, color=INK, edgecolor="white", lw=0.8, zorder=6)
    ax.scatter(*SUMMIT[::-1], marker="*", s=200, color=AMB, edgecolor=INK, lw=0.6, zorder=6)


def _map_data():
    M = pd.read_csv(f"{VV.V}/v3_pnsn_matches.csv")
    P = pd.read_csv(f"{VV.V}/matches_pnsn.csv", usecols=["evid", "lat", "lon"], low_memory=False).drop_duplicates("evid")
    M = M.merge(P, on="evid", how="left")
    M["state"] = np.where(M.v3_label == "missed", "missed", np.where(M.v3_label == M.etype, "right", "wrong"))
    return M


def slide_map_near():
    M = _map_data(); k = np.cos(np.radians(SUMMIT[0])); R_ = 23
    lims = (SUMMIT[1] - R_ / 111.19 / k, SUMMIT[1] + R_ / 111.19 / k, SUMMIT[0] - R_ / 111.19, SUMMIT[0] + R_ / 111.19)
    H, ext = _dem(lims[2], lims[3], lims[0], lims[1], 11)
    f = fig_("Near Rainier, v3 misses few PNSN events, and the misses have no spatial pattern",
             "Every PNSN event 2010-2025 at its PNSN location: found and labelled right, found with another label, or missed by v3.")
    for i, (row, lab, ttl_) in enumerate([("su", "su", "PNSN surface events (su), ≤ 20 km"), ("eq_in", "eq", "PNSN earthquakes, ≤ 22 km")]):
        D = M[M.row == row]; ax = f.add_axes([0.03 + i * 0.49, 0.05, 0.45, 0.76])
        _relief(ax, H, ext, lims); _events_on_map(ax, D, (5, 10, 20), lab)
        fr = (D.state != "missed").mean(); rt = (D.state == "right").sum() / (D.state != "missed").sum()
        ax.set_title(f"{ttl_}\nfound {fr * 100:.0f}% (chance {D.v3_chance.mean() * 100:.0f}%), right label {rt * 100:.0f}% of found", loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=9.5, markerscale=1.0)
    foot(f, "Symbol size = PNSN magnitude. ▲ = the 16 v3 stations. Found = a v3 onset within -15..+30 s of the PNSN time; 'chance' = rate of such matches at shifted times. Relief: AWS terrain tiles (USGS 3DEP).")
    f.savefig(f"{OUT}/1b_map_near.png"); plt.close(f)


def slide_map_far():
    M = _map_data(); k = np.cos(np.radians(SUMMIT[0])); R_ = 105
    lims = (SUMMIT[1] - R_ / 111.19 / k, SUMMIT[1] + R_ / 111.19 / k, SUMMIT[0] - R_ / 111.19, SUMMIT[0] + R_ / 111.19)
    H, ext = _dem(lims[2], lims[3], lims[0], lims[1], 9)
    f = fig_("Farther out, v3 misses small earthquakes and blasts, by design",
             "v3 keeps only events seen by ≥ 3 of 16 stations within 20 km of the summit, so distant small events drop out.")
    for i, (row, lab, ttl_) in enumerate([("eq_out", "eq", "PNSN earthquakes, 22-75 km"), ("px", "px", "PNSN blasts (px), 20-100 km")]):
        D = M[M.row == row]; ax = f.add_axes([0.03 + i * 0.49, 0.05, 0.45, 0.76])
        _relief(ax, H, ext, lims); _events_on_map(ax, D, (22, 50, 75, 100), lab)
        fr = (D.state != "missed").mean(); rt = (D.state == "right").sum() / (D.state != "missed").sum()
        mm = D.groupby(D.state == "missed").mag.median()
        ax.set_title(f"{ttl_}\nfound {fr * 100:.0f}% (chance {D.v3_chance.mean() * 100:.0f}%), right label {rt * 100:.0f}%; "
                     f"median M missed {mm.get(True, np.nan):.1f} vs found {mm.get(False, np.nan):.1f}", loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=9.5)
    foot(f, "Symbol size = PNSN magnitude. ▲ = the 16 v3 stations. Rings 22, 50, 75, 100 km from the summit. Relief: AWS terrain tiles (USGS 3DEP).")
    f.savefig(f"{OUT}/1c_map_far.png"); plt.close(f)
