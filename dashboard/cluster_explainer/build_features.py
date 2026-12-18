"""Data for the "48 clues" section of the su clustering explainer: data/features.json.

For each of the 48 clustering features (src/cluster/sweep_v3.py --drop-pulses): its family, a plain description, how
it is computed (src/subtype/feasibility.py long_features / multi_features, src/su_features.py extract_features), why
it is in the set, eta^2 against the k=4 clusters (how much it separates the boxes) and its median per box. Also the
feature correlation matrix (|Spearman| on the su sample; redundancy), the five features left out and why, and one
worked example (the k=4 'Long rumble' example event) with the long-window envelope of its best station marked with
the event start / peak / end and the 50/25/10 % levels, its spectrum with peak / centroid / roll-off, and the
normalised envelopes of all its stations by distance from the summit.
  ~/miniconda3/envs/surface/bin/python dashboard/cluster_explainer/build_features.py
"""
import os, sys, json
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "src", "subtype")); sys.path.insert(0, os.path.join(REPO, "src"))
import feasibility as F                                       # noqa: E402

W = "/data/wsd01/ak287/cluster_v3"
SUMMIT = F.VOLC["Rainier"]

# family, plain words, how it is measured, why it is in the set
L = "long"; E = "env"; S = "spec"; T = "tf"; M = "multi"
FEATS = {
    "L_dur_noise_s":  (L, "How long the shaking stays above the background", "Seconds the 1-20 Hz envelope stays above 2x the pre-event noise around the peak (gaps up to 30 s allowed)", "Avalanches and debris flows shake for minutes, rockfalls and icequakes for seconds"),
    "L_dur50_s":      (L, "Time spent above half the peak", "Seconds the envelope is >= 50% of its peak (and > 2x noise)", "Length measured relative to the event itself, so it does not grow with loudness"),
    "L_dur25_s":      (L, "Time spent above a quarter of the peak", "Same, at 25% of the peak", "Same idea at a lower level: catches the long tail of a flow"),
    "L_dur10_s":      (L, "Time spent above a tenth of the peak", "Same, at 10% of the peak", "Same idea, lowest level"),
    "L_rise_s":       (L, "How long it takes to build up", "Seconds from the event start (envelope first > 2x noise) to the peak", "A flow grows as it picks up material; a snap or impact peaks at once"),
    "L_decay_s":      (L, "How long it takes to die away", "Seconds from the peak to the event end", "Long tails mean a long-running source or a long path"),
    "L_rise_frac":    (L, "Build-up as a share of the whole event", "rise time / total duration", "Shape, independent of size: early peak (impact) vs late peak (growing flow)"),
    "L_time_centroid": (L, "Where in time the energy sits", "Energy-weighted mean time inside the event, 0 = start, 1 = end", "Front-loaded (rockfall impact) vs back-loaded (growing avalanche)"),
    "L_first_quarter_energy": (L, "Share of energy in the first quarter", "Energy in the first 25% of the event / total event energy", "Same question as the time centroid, measured a second way"),
    "L_env_flatness": (L, "How even the shaking is", "Geometric mean / arithmetic mean of the event envelope (1 = flat, 0 = one spike)", "Sustained, cigar-shaped shaking (flows) vs one spike"),
    "L_fi_early":     (L, "Pitch at the start", "log10 energy ratio 8-20 Hz / 1-3 Hz from start to peak", "Impacts and cracks start high-pitched; flows start low"),
    "L_fi_peak":      (L, "Pitch at the peak", "Same ratio in the 5 s around the peak", "The pitch of the strongest part of the event"),
    "L_fi_late":      (L, "Pitch at the end", "Same ratio in the last third of the event", "Pitch at the end: high frequencies die faster over long paths and in flows"),
    "L_fi_change":    (L, "Does the pitch go down or up?", "late pitch - early pitch", "Many mass movements drop in pitch as they go (Allstadt & Malone 2014 style frequency index)"),
    "L_dur_hi_over_lo": (L, "Does the high pitch last as long as the low pitch?", "duration above 25% of peak in 8-20 Hz / same in 1-3 Hz", "Separates short high-frequency bursts riding on a long low-frequency flow"),
    "L_peak_lag_hi_lo_s": (L, "Does the high pitch peak before the low pitch?", "time of 8-20 Hz peak - time of 1-3 Hz peak (s)", "Impacts first, flow later; earthquakes peak together"),
    "duration_s":     (E, "Event length (short-window version)", "Length around the peak above 2x noise, floored at 20% of peak; 0.5 s analytic envelope", "From the older su feature set (A&M 2014 axes); kept so the two windows can be compared"),
    "rise_time_s":    (E, "Build-up time (short-window version)", "Last time below 20% of peak before the peak -> peak", "Emergent vs impulsive start"),
    "decay_time_s":   (E, "Die-away time (short-window version)", "Peak -> envelope back under the threshold", "Same as above for the tail"),
    "rise_ratio":     (E, "Build-up share (short-window version)", "rise / (rise + decay)", "Shape independent of size"),
    "env_kurtosis":   (E, "How spiky the envelope is", "Kurtosis of the event envelope", "A lone spike (glitch, icequake) has high kurtosis, a cigar low"),
    "env_skew":       (E, "How lopsided the envelope is", "Skewness of the event envelope", "Fast start + slow tail vs symmetric"),
    "crest_factor":   (E, "Peak compared to the typical level", "max |trace| / RMS over the event", "Impulsive events have one huge sample"),
    "onset_sharpness": (E, "How sudden the start is", "Steepest rise of the log envelope, scaled by the peak", "A snap or crack starts at once, a slide starts slowly"),
    "coda_decay_rate": (E, "How fast the tail fades", "Slope of log envelope after the peak (1/s)", "Scattering and attenuation: earthquakes have a classic coda"),
    "env_rms_ratio":  (E, "Average level compared to the peak", "mean envelope / peak envelope", "Sustained (high) vs spiky (low)"),
    "peak_freq_hz":   (S, "The loudest pitch", "Frequency of the Welch spectrum maximum (1-20 Hz)", "The single strongest frequency of the event"),
    "spec_centroid_hz": (S, "The average pitch", "Power-weighted mean frequency", "The main pitch clue: earthquakes and impacts are higher, flows and long-period events lower"),
    "spec_bandwidth_hz": (S, "How wide the range of pitches is", "Power-weighted spread around the centroid", "Narrow (one tone) vs broadband"),
    "spec_rolloff85_hz": (S, "Pitch below which 85% of the energy sits", "85th percentile of the cumulative spectrum", "How far up the high frequencies reach"),
    "freq_index":     (S, "High pitch vs low pitch ratio", "log10 mean amplitude 5-15 Hz / 1-5 Hz", "Standard volcano-seismology frequency index (Buurman & West 2006)"),
    "spec_flatness":  (S, "Tone or hiss?", "Geometric / arithmetic mean of the spectrum (0 tonal, 1 white)", "Harmonic tremor-like signals vs broadband crashes"),
    "band_ratio_1_3": (S, "Share of energy at 1-3 Hz", "Power in 1-3 Hz / total 1-20 Hz", "The spectrum in four coarse bins, no single number"),
    "band_ratio_3_6": (S, "Share of energy at 3-6 Hz", "Power in 3-6 Hz / total", "Same"),
    "band_ratio_6_10": (S, "Share of energy at 6-10 Hz", "Power in 6-10 Hz / total", "Same"),
    "band_ratio_10_20": (S, "Share of energy at 10-20 Hz", "Power in 10-20 Hz / total", "Same"),
    "centroid_drift_hz": (T, "Does the average pitch slide during the event?", "Linear trend of the spectral centroid over the event (Hz across the event)", "Pitch gliding is a mark of some flows and of path effects"),
    "centroid_ratio_late_early": (T, "Average pitch, end vs start", "centroid in the late part / centroid in the early part", "Same question as above, as a ratio"),
    "M_amp_spread":   (M, "Do stations hear it equally loudly?", "Std of log10 peak ground velocity over stations", "A source next to one station (noise, local ice crack) is loud there only"),
    "M_amp_vs_summit_slope": (M, "Is it louder near the summit?", "log10 peak velocity per km of station distance from the summit", "Summit sources fade with distance from the summit"),
    "M_peak_time_spread_s": (M, "Do all stations peak at the same time?", "Interquartile range of station peak times (s)", "A point source peaks everywhere within seconds; a moving flow does not"),
    "M_peak_time_vs_summit_s_per_km": (M, "Does the peak arrive later lower down?", "Slope of peak time against station distance from summit (s/km)", "Positive = energy moving downhill, as an avalanche or debris flow does"),
    "M_peak_time_vs_summit_rho": (M, "Same, as a rank correlation", "Spearman correlation of peak time with distance from summit", "Same, robust to one odd station"),
    "M_env_similarity": (M, "Do the stations see the same shape?", "Median correlation of normalised envelopes over station pairs", "A big real event looks alike everywhere; wind or a local glitch does not"),
    "M_centroid_shift_km": (M, "Does the loud part move away from the summit?", "Amplitude-weighted station distance from the summit, late half minus early half (km)", "Another way to see a source travelling downhill"),
    "M_centroid_shift_rho": (M, "Same, as a trend through the event", "Rank correlation of that weighted distance with time", "Same, robust"),
    "M_fi_spread":    (M, "Do stations hear the same pitch?", "Std over stations of the frequency index at the peak", "Big spread = path or site effects dominate"),
    "M_dur_spread":   (M, "Do stations hear the same length?", "Std over stations of log10 duration above 25% of peak", "Big spread = a local source or noise at some stations"),
}
LEFT_OUT = {
    "L_snr_db": "Loudness over the background. A clue about how well we heard it, not what it was.",
    "n_sta_rec": "Number of stations with data. Depends on the network that year.",
    "M_n_sta": "Number of stations that saw the event. Depends on size and the network.",
    "L_n_pulses": "Count of separate bursts. Is 1 for most events, so it acted as an on/off switch.",
    "L_pulse_spacing_s": "Time between bursts. Is 0 whenever there is one burst, same problem.",
}
FAM = {L: ("Length and shape, long window", "2-s RMS envelope in the full 12-min window (120 s before to 600 s after the start), median over the 3 best stations"),
       E: ("Length and shape, short window", "0.5-s analytic envelope around the peak, median over the 3 best stations"),
       S: ("Pitch", "Welch spectrum of the event, 1-20 Hz, median over the 3 best stations"),
       T: ("Pitch over time", "Spectral centroid in short windows through the event, median over the 3 best stations"),
       M: ("Across stations", "All stations that recorded the event (up to 8 of the 16 v3 stations)")}


def eta2(y, g):
    ok = np.isfinite(y); y, g = y[ok], g[ok]; m = y.mean()
    return float(sum((y[g == c].mean() - m) ** 2 * (g == c).sum() for c in np.unique(g)) / ((y - m) ** 2).sum())


def env_rms(x, fs, f1=1, f2=20):
    x = ss.detrend(np.asarray(x, float))
    return F._rms(ss.sosfiltfilt(ss.butter(4, [f1, min(f2, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)


def main():
    assert len(FEATS) == 48, len(FEATS)
    Fe = pd.read_csv(os.path.join(W, "features.csv"))
    lab = pd.read_csv(os.path.join(W, "sweep_nopulse", "labels_k4.csv"))
    su = Fe.merge(lab[lab.label == "su"], on="id")
    # same box order as explain.json (low -> high spectral centroid)
    order = su.groupby("cluster").spec_centroid_hz.median().sort_values().index.tolist()
    su["box"] = su.cluster.map({c: i for i, c in enumerate(order)})
    g = su.box.to_numpy()
    rows = []
    for k, (fam, plain, how, why) in FEATS.items():
        y = su[k].to_numpy(float)
        rows.append(dict(key=k, fam=fam, plain=plain, how=how, why=why, eta2=round(eta2(y, g), 3),
                         med=[round(float(np.nanmedian(y[g == b])), 3) for b in range(4)],
                         q=[round(float(np.nanpercentile(y, p)), 3) for p in (5, 50, 95)]))
    keys = list(FEATS)
    cor = su[keys].rank().corr().abs().round(2).fillna(0).to_numpy().tolist()

    # worked example: the Long rumble example event of explain.json
    ex = json.load(open(os.path.join(HERE, "data", "explain.json")))["clusters4"][2]["example"]
    z = np.load(os.path.join(W, "wave_multi", f"{ex['id']}.npz"), allow_pickle=True)
    st = list(z["stations"]); i = st.index(ex["station"])
    x, fs = z["data"][i], float(z["fs"][i])
    e = env_rms(x, fs)
    noise = np.median(e[:int(F.LONG_PRE - 30)]); i0 = int(F.LONG_PRE - 30)
    ip = i0 + int(np.argmax(e[i0:])); pk = e[ip]; above = e > 2 * noise
    a = ip
    while a > i0 and (above[a - 1] or above[max(i0, a - 30):a].any()): a -= 1
    b = ip
    while b < len(e) - 1 and (above[b + 1] or above[b + 1:b + 31].any()): b += 1
    fr = Fe.set_index("id").loc[ex["id"]]
    t = np.arange(len(e)) - F.LONG_PRE
    lo, hi = max(0, a - 60), min(len(e), b + 60)
    work = dict(id=ex["id"], station=ex["station"], t0=ex["t0"], t=t[lo:hi].tolist(),
                env=np.round(e[lo:hi] / pk, 4).tolist(), noise=round(float(noise / pk), 5),
                start=float(t[a]), peak=float(t[ip]), end=float(t[b]),
                vals={k: (None if not np.isfinite(fr[k]) else round(float(fr[k]), 3)) for k in keys})
    xx = ss.detrend(np.asarray(x, float))
    seg = xx[int((F.LONG_PRE + t[a]) * fs): int((F.LONG_PRE + t[b] + 1) * fs)]
    ff, pp = ss.welch(seg, fs=fs, nperseg=int(4 * fs))
    m = (ff >= 1) & (ff <= 20)
    work["freq"] = np.round(ff[m], 2).tolist(); work["psd"] = np.round(10 * np.log10(pp[m] / pp[m].max()), 1).tolist()
    sta = []
    for xs, fss, la, lo_, ns in zip(z["data"], z["fs"], z["lat"], z["lon"], z["stations"]):
        if len(xs) < (F.LONG_PRE + 60) * fss or np.allclose(xs, 0):
            continue
        es = env_rms(xs, float(fss))
        nz = np.median(es[:i0])
        if not nz > 0 or es[i0:].max() < 3 * nz:
            continue
        ipk = i0 + int(np.argmax(es[i0:]))
        sta.append(dict(sta=str(ns), km=round(float(F.km(la, lo_, *SUMMIT)), 1), peak_t=float(ipk - F.LONG_PRE),
                        env=np.round(es[lo:hi] / es[i0:].max(), 3).tolist()))
    work["stations"] = sorted(sta, key=lambda s: s["km"])
    out = dict(feats=rows, fam={k: dict(name=v[0], where=v[1]) for k, v in FAM.items()}, left_out=LEFT_OUT,
               cor=cor, work=work, n_su=int(len(su)))
    json.dump(out, open(os.path.join(HERE, "data", "features.json"), "w"), separators=(",", ":"))
    print("wrote", os.path.getsize(os.path.join(HERE, "data", "features.json")) // 1024, "KB;", len(sta), "stations in the example")
    print(pd.DataFrame(rows).sort_values("eta2", ascending=False)[["key", "fam", "eta2"]].head(12).to_string(index=False))
    print(pd.DataFrame(rows).groupby("fam").eta2.agg(["count", "mean", "max"]).round(3))
    c = np.array(cor); np.fill_diagonal(c, 0)
    print("pairs with |rho| > 0.8:", int((c > 0.8).sum() // 2))


if __name__ == "__main__":
    main()
