exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_head.py").read())
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/trends")
import climate_clean as CL, statsmodels.api as sm
from su_subsets import cleaned
from scipy import stats
import matplotlib.dates as mdates
Sx, Dx, _ = cleaned(); w = CL.weather()
X = Dx[["d", "year", "month"]].copy(); X["season"] = X.month.map(CL.SEASON); X["dt"] = pd.to_datetime(X.d)
X = X.merge(w[["t_anom", "lp", "ls"]], left_on="dt", right_index=True, how="left").dropna(subset=["t_anom"]).reset_index(drop=True)
N = Sx.groupby("day").size() if "day" in Sx else Sx.groupby("d").size()
y = N.reindex(X.d, fill_value=0).reset_index(drop=True)
r, dsg = CL.fit(X, y)
doy = w.index.dayofyear; norm = w.tmax.groupby(doy).mean().rolling(31, center=True, min_periods=1).mean()
w["norm"] = norm.reindex(doy).to_numpy()
BOX = dict(boxstyle="round,pad=0.6,rounding_size=0.02", fc=TINT, ec="none")

# ---------- 5a: weather -> daily anomaly (worked example) ----------
a0, a1 = "2021-06-01", "2021-09-30"; ww = w.loc[a0:a1]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Step 1: weather → a daily anomaly", "Worked example: Paradise, summer 2021 (with the late-June heat dome), and the surface events counted each day")
fmt = mdates.DateFormatter("%b"); L = 0.08; Wd = 0.5
p1 = fig.add_axes([L, 0.56, Wd, 0.22]); p2 = fig.add_axes([L, 0.37, Wd, 0.16], sharex=p1); p3 = fig.add_axes([L, 0.16, Wd, 0.18], sharex=p1)
p1.plot(ww.index, ww.tmax, color=INK2, lw=1.4, label="daily max temperature")
p1.plot(ww.index, ww.norm, color=INK, lw=2, ls=(0, (4, 2)), label="normal for that date (2010–25 mean)")
p1.fill_between(ww.index, ww.tmax, ww.norm, where=ww.tmax >= ww.norm, color=BAD, alpha=0.25, lw=0)
p1.fill_between(ww.index, ww.tmax, ww.norm, where=ww.tmax < ww.norm, color=SU, alpha=0.25, lw=0)
p1.set_ylabel("°C"); p1.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, 0.98), ncol=2, handlelength=1.8)
p1.text(-0.11, 1.0, "A", transform=p1.transAxes, fontsize=14, fontweight="bold", color=INK)
p2.bar(ww.index, ww.t_anom, 1.0, color=np.where(ww.t_anom >= 0, BAD, SU), lw=0); p2.axhline(0, color=INK2, lw=0.8)
p2.set_ylabel("3-day\nanomaly °C", fontsize=11); p2.text(-0.11, 0.9, "B", transform=p2.transAxes, fontsize=14, fontweight="bold", color=INK)
use = X.set_index("dt").loc[a0:a1]; cnt = y.set_axis(X.dt).loc[a0:a1]
p3.bar(cnt.index, cnt.values, 1.0, color=SU, lw=0)
miss = pd.date_range(a0, a1).difference(use.index)
for dd in miss: p3.axvspan(dd - pd.Timedelta(hours=12), dd + pd.Timedelta(hours=12), color=GRID, lw=0)
p3.set_ylabel("surface\nevents / day", fontsize=11); p3.text(-0.11, 0.9, "C", transform=p3.transAxes, fontsize=14, fontweight="bold", color=INK)
p3.text(1.0, 1.02, "grey = day not usable (RCS or LO2 down)", transform=p3.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK2)
for p in (p1, p2, p3): p.grid(axis="y", color=GRID); p.set_axisbelow(True); p.tick_params(labelsize=10.5)
for p in (p1, p2): plt.setp(p.get_xticklabels(), visible=False)
p3.xaxis.set_major_locator(mdates.MonthLocator()); p3.xaxis.set_major_formatter(fmt)
hd = pd.Timestamp("2021-06-29"); hw = w.loc[hd]
p2.annotate("29 Jun: +%.0f °C" % hw.t_anom, xy=(hd, hw.t_anom), xytext=(hd + pd.Timedelta(days=12), hw.t_anom - 2), fontsize=10.5, color=INK, va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
t3 = w.loc[hd - pd.Timedelta(days=2):hd]
rx = 0.63
fig.text(rx, 0.78, "How each day gets its numbers", fontsize=13.5, fontweight="bold", color=INK, va="top")
fig.text(rx, 0.72, "Normal for each calendar date:", fontsize=11.5, color=INK2, va="top")
fig.text(rx + 0.01, 0.675, r"$\bar{T}(\mathrm{date}) = $ mean daily max on that date, 2010–25," + "\n" + "smoothed over 31 days", fontsize=12, color=INK, va="top", linespacing=1.4)
fig.text(rx, 0.585, "3-day temperature anomaly (panel B):", fontsize=11.5, color=INK2, va="top")
fig.text(rx + 0.01, 0.54, r"$a_d = \frac{1}{3}\sum_{k=0}^{2}\left[\,T_{d-k} - \bar{T}(\mathrm{date}_{d-k})\,\right]$", fontsize=15, color=INK, va="top")
fig.text(rx + 0.01, 0.455, "29 Jun 2021: max " + ", ".join(f"{v:.0f}" for v in t3.tmax) + " °C over 3 days,\nnormal ≈ "
         + f"{t3.norm.mean():.0f} °C  →  $a_d$ = +{hw.t_anom:.1f} °C", fontsize=11.5, color=INK, va="top", linespacing=1.4)
fig.text(rx, 0.36, "Rain and new snow (same day, log scale):", fontsize=11.5, color=INK2, va="top")
fig.text(rx + 0.01, 0.315, r"$p_d = \log_2(1 + \mathrm{rain\ mm})$" + "\n" + r"$s_d = \log_2(1 + \mathrm{new\ snow\ cm})$", fontsize=14, color=INK, va="top", linespacing=1.6)
fig.text(rx + 0.01, 0.2, "+1 in $p_d$ or $s_d$ = twice as much rain or snow.\n$N_d$ = surface events that day (panel C).", fontsize=11.5, color=INK, va="top", linespacing=1.4)
fig.text(0.04, 0.085, "Only anomalies enter the model, never the raw temperature: Paradise is 2,800 m below the summit, but its warm and cold spells are shared.", fontsize=11.5, color=INK, va="top")
foot(fig, "Weather: NRCS SNOTEL 679 Paradise (daily max T, precipitation, snow depth). Counts: cleaned RCS + LO2 surface events. src/trends/climate_clean.py: weather().")
fig.savefig(f"{OUT}/5a_weather_anomaly.png"); plt.close(fig)

# ---------- 5a2: the count model ----------
d0 = sm.add_constant(pd.DataFrame({**{f"m{m}": (X.month == m).astype(float) for m in range(2, 13)}, "trend": (X.year - 2017.5) / 15}))
mu0 = sm.GLM(y, d0, family=sm.families.NegativeBinomial(alpha=0.3)).fit().predict(d0)   # season + trend only
sm_ = X.season == "summer"; edges = [-12, -6, -3, -1, 1, 3, 6, 17]
bi = pd.cut(X.t_anom[sm_], edges); g = pd.DataFrame(dict(n=y[sm_], mu=mu0[sm_], a=X.t_anom[sm_], b=bi)).groupby("b")
B_ = g.agg(n=("n", "sum"), mu=("mu", "sum"), a=("a", "mean"), days=("n", "size")).reset_index()
B_["r"] = B_.n / B_.mu; B_["lo"] = stats.chi2.ppf(0.05, 2 * B_.n) / 2 / B_.mu; B_["hi"] = stats.chi2.ppf(0.95, 2 * B_.n + 2) / 2 / B_.mu
bT = r.params["T_summer"]; CCj = json.load(open(f"{T}/climate_clean.json"))["all su"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Step 2: count model with the seasons taken out", "Each day's surface-event count vs that day's weather, after the seasonal cycle and the long-term trend are removed")
fig.text(0.04, 0.77, "The model (all 2010–25 usable days)", fontsize=13.5, fontweight="bold", color=INK, va="top")
fig.text(0.05, 0.70, r"$N_d \sim \mathrm{NegBin}(\mu_d,\ \alpha = 0.3)$", fontsize=16, color=INK, va="top")
fig.text(0.05, 0.62, r"$\log \mu_d = c + m_{\mathrm{month}} + \beta_{\mathrm{season}}\,a_d + \gamma_{\mathrm{season}}\,p_d + \delta\,s_d^{\mathrm{winter}} + \tau\,\frac{\mathrm{year} - 2017.5}{15}$", fontsize=15, color=INK, va="top")
rows_ = [(r"$m_{\mathrm{month}}$", "one number per month: the seasonal cycle"),
         (r"$\beta_{\mathrm{season}}$", "temperature effect; summer, spring/autumn, winter"),
         (r"$\gamma_{\mathrm{season}},\ \delta$", "rain effect per season; new-snow effect in winter"),
         (r"$\tau$", "slow 15-year trend, so weather cannot borrow it")]
for i, (k_, v_) in enumerate(rows_):
    fig.text(0.06, 0.51 - i * 0.05, k_, fontsize=13.5, color=INK, va="top"); fig.text(0.15, 0.505 - i * 0.05, v_, fontsize=11.5, color=INK2, va="top")
fig.text(0.04, 0.29, "Reading it", fontsize=13.5, fontweight="bold", color=INK, va="top")
fig.text(0.05, 0.245, r"factor per +1 °C $= e^{\beta}$" + f";  summer: $e^{{{bT:.4f}}}$ = ×{np.exp(bT):.3f} (+{(np.exp(bT) - 1) * 100:.1f}% per day)\n"
         + "90% range: refit on 300 resamples of whole years\n"
         + r"weather alone: $w_d = \exp(\beta a_d + \gamma p_d + \delta s_d)$, yearly mean of $w_d$" + f" → ×{CCj['weather_only']['f']:.2f} over 15 years",
         fontsize=11.5, color=INK, va="top", linespacing=1.6)
c = fig.add_axes([0.66, 0.24, 0.31, 0.46])
c.errorbar(B_.a, B_.r, yerr=[B_.r - B_.lo, B_.hi - B_.r], fmt="o", ms=8, color=SU, capsize=4, lw=1.8, label="observed ÷ seasonal expectation")
aa = np.linspace(-9, 14, 50); c.plot(aa, np.exp(bT * aa), color=INK, lw=2, label=r"model: $e^{\beta a}$, summer")
for _, b_ in B_.iterrows(): c.text(b_.a, b_.hi + 0.03, f"{b_.days}", ha="center", fontsize=8.5, color=INK2)
c.axhline(1, color=INK2, lw=1, ls=(0, (3, 2))); c.set_ylim(0.5, 1.6); c.set_xlabel("3-day temperature anomaly $a_d$ (°C)"); c.set_ylabel("events per day, relative")
c.grid(color=GRID); c.set_axisbelow(True); c.tick_params(labelsize=10.5)
c.legend(frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.6)
c.text(0, 1.2, "Check on summer days", transform=c.transAxes, fontsize=13, fontweight="bold", color=INK, va="bottom")
c.text(1.0, -0.2, "small numbers = days in each bin", transform=c.transAxes, ha="right", fontsize=9, color=INK2)
fig.text(0.04, 0.1, f"Hotter summer days have slightly more events: +{(np.exp(bT) - 1) * 100:.1f}% per °C, about +{(np.exp(8 * bT) - 1) * 100:.0f}% on a +8 °C day. Its 90% range [0.996–1.022] includes no effect\n(bin bars show count noise only; the range resamples whole years, so it also carries year-to-year swings).", fontsize=11.5, color=INK, va="top")
foot(fig, "src/trends/climate_clean.py (design, fit, boot); statsmodels GLM, negative binomial α = 0.3. Expectation in the check = month + trend model without weather.")
fig.savefig(f"{OUT}/5a2_weather_model.png"); plt.close(fig)
