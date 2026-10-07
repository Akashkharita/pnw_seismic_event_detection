#!/usr/bin/env python
"""Review section 6.2 -- validate the azimuth-independence assumption.

Coda corrections are justified by the claim that late-lapse coda amplitude is
independent of source azimuth (Rautian & Khalturin, 1978). The Rainier
calibration set leans on that claim hard: 51 % of events arrive from the NW
sector and only ~1 % from the SE, a 61:1 imbalance driven by Puget Sound /
Seattle-fault seismicity.

If the assumption holds, corrections derived from NW events alone and from
everything-else alone must agree within their own sampling scatter. This script
derives both, independently, and tests that.

Only the event population differs between the two runs. Frequency bands, s2n,
elapsed times, radii, reference station and the correction code path are
identical -- both go through calc_amplitude_corrections(), so this exercises
Stage C itself rather than a reimplementation of it.

Each run inserts its own coda_corr_method row (method_key = lastrowid), so the
two subsets and the eventual full-catalogue run cannot overwrite one another,
in the database or in the correction filenames.

Usage:
    python review/azimuth_split_test.py [--out review/azimuth_comparison.csv]
"""

import argparse
import collections
import csv
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)

import amploc_pnwstore  # noqa: E402  installs the PNWstore adapter

amploc_pnwstore.install()

from amploc.interface_helper import get_paths, load_config  # noqa: E402
from amploc.lib.calc import amp_correct  # noqa: E402
from obspy.geodetics import gps2dist_azimuth  # noqa: E402

DEFAULT_CFG = os.path.join(SRC, "amploc-1.0.0", "config", "rainier_config.yaml")

# Sector definition matches the review's azimuth histogram: back-azimuth
# measured from the correction centre (the volcano) to the event, via the same
# obspy gps2dist_azimuth the pipeline uses elsewhere.
NW_LO, NW_HI = 315.0, 360.0


def event_azimuths(cnx, lat0, lon0):
    cur = cnx.cursor()
    out = {}
    for ek, lat, lon in cur.execute("select event_key, lat, lon from event"):
        if lat is None or lon is None:
            continue
        _, az, _ = gps2dist_azimuth(lat0, lon0, lat, lon)
        out[ek] = az
    return out


def robust_median_se(values):
    """Median and its standard error, estimated robustly.

    SE(median) ~= 1.2533 * sigma / sqrt(n), with sigma from the MAD so that a
    few wild ratios do not inflate the error bar and hide a real difference.
    """
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    n = v.size
    if n == 0:
        return np.nan, np.nan, 0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    sigma = 1.4826 * mad
    if sigma == 0:  # degenerate spread; fall back to the sample std
        sigma = float(np.std(v, ddof=1)) if n > 1 else 0.0
    se = 1.2533 * sigma / math.sqrt(n) if n else np.nan
    return med, se, n


def run_subset(config, region_path, label, keep_events, captured):
    """Run Stage C's correction calculation over one event subset."""
    original_get_quakes = amp_correct.get_quakes
    original_get_coda_corr = amp_correct.get_coda_corr

    def filtered_get_quakes(cnx, lat, lon, **kw):
        evid, evlat, evlon, evdep, evt = original_get_quakes(cnx, lat, lon, **kw)
        keep = [i for i, e in enumerate(evid) if e in keep_events]
        print(f"  [{label}] get_quakes: {len(evid)} in window -> {len(keep)} in subset")
        pick = lambda seq: [seq[i] for i in keep]
        return pick(evid), pick(evlat), pick(evlon), pick(evdep), pick(evt)

    def capturing_get_coda_corr(event_keys, center_freq, method_dict, cnx):
        res = original_get_coda_corr(event_keys, center_freq, method_dict, cnx)
        if res is None:
            return res
        ratio = res[0]
        for nslc, vals in ratio.items():
            if vals:
                captured[(label, nslc, center_freq)] = list(vals)
        return res

    cfg = dict(config)
    cfg["comment"] = f"AZIMUTH TEST [{label}] -- {config['comment']}"

    amp_correct.get_quakes = filtered_get_quakes
    amp_correct.get_coda_corr = capturing_get_coda_corr
    try:
        method_key = amp_correct.calc_amplitude_corrections(cfg, region_path)
    finally:
        amp_correct.get_quakes = original_get_quakes
        amp_correct.get_coda_corr = original_get_coda_corr
    print(f"  [{label}] method_key = {method_key}")
    return method_key


def analyze(rows, ref_sta, mk_a, mk_b, args):
    """Aggregate test for a systematic azimuthal offset.

    The per-pair z-test below asks whether any SINGLE station-frequency differs
    between the subsets. That is the wrong question on its own: a small offset
    common to every station is invisible pair-by-pair (each difference sits
    inside its own error bar) yet is exactly what a violation of azimuth
    independence would look like. So test the DIRECTIONS jointly -- under the
    null, NW should come out higher about half the time.

    The reference station is excluded throughout: its ratio is 1.000 by
    construction with zero scatter, so it contributes z = inf and no
    information.
    """
    import math as _m

    pairs = [
        (r["nslc"], r["freq"], r["corr_nw"], r["corr_other"])
        for r in rows
        if r["verdict"] != "insufficient"
        and r["nslc"] != ref_sta
        and r["corr_nw"] > 0
        and r["corr_other"] > 0
    ]
    if len(pairs) < 10:
        print("\n[aggregate test skipped: too few comparable pairs]")
        return
    lr = np.array([_m.log10(a / b) for _, _, a, b in pairs])
    n = lr.size
    n_hi = int((lr > 0).sum())

    print(f"\n=== aggregate test for systematic azimuthal offset ===")
    print(f"comparable pairs (reference {ref_sta} excluded): {n}")
    print(f"  NW higher: {n_hi}    non-NW higher: {n - n_hi}    (null expects {n/2:.0f}/{n/2:.0f})")
    try:
        from scipy import stats

        p_sign = stats.binomtest(n_hi, n, 0.5).pvalue
        p_wil = stats.wilcoxon(lr).pvalue
        ci = stats.t.interval(0.95, n - 1, loc=lr.mean(), scale=stats.sem(lr))
        print(f"  sign test p = {p_sign:.2e}")
        print(f"  Wilcoxon signed-rank p = {p_wil:.2e}")
        print(f"  offset = {100*(10**lr.mean()-1):+.1f}%  "
              f"(95% CI {100*(10**ci[0]-1):+.1f}% .. {100*(10**ci[1]-1):+.1f}%)")
        systematic = p_sign < 0.01
    except ImportError:
        print("  (scipy unavailable; reporting descriptive statistics only)")
        print(f"  offset = {100*(10**lr.mean()-1):+.1f}%")
        systematic = abs(n_hi - n / 2) > 3 * _m.sqrt(n * 0.25)
    print(f"  random scatter about the offset: sd = {100*(10**lr.std(ddof=1)-1):.0f}%")
    print(f"  AGGREGATE VERDICT: "
          f"{'SYSTEMATIC OFFSET DETECTED' if systematic else 'no systematic offset'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--out", default=os.path.join(HERE, "azimuth_comparison.csv"))
    ap.add_argument("--min-n", type=int, default=20,
                    help="only compare pairs with at least this many ratios in BOTH subsets")
    ap.add_argument("--z-flag", type=float, default=3.0)
    ap.add_argument("--pct-flag", type=float, default=20.0,
                    help="practical-significance threshold, percent difference in the correction")
    ap.add_argument("--from-csv", default=None,
                    help="re-run only the analysis over an existing comparison CSV")
    args = ap.parse_args()

    config = load_config(args.config)
    if args.from_csv:
        with open(args.from_csv) as fh:
            rows = []
            for r in csv.DictReader(fh):
                for k in ("n_nw", "n_other"):
                    r[k] = int(r[k])
                for k in ("corr_nw", "se_nw", "corr_other", "se_other", "z", "pct_diff"):
                    r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
                rows.append(r)
        analyze(rows, config["ref_sta"], None, None, args)
        return 0

    paths = get_paths(config)
    from amploc.lib.utils.amp_db_tools import get_db_connection

    cnx = get_db_connection(paths["db_path"])
    az = event_azimuths(cnx, config["correction_lat"], config["correction_lon"])

    nw = {e for e, a in az.items() if NW_LO <= a < NW_HI}
    other = {e for e in az if e not in nw}
    print(f"azimuth split from ({config['correction_lat']}, {config['correction_lon']}):")
    print(f"  NW  [{NW_LO:.0f},{NW_HI:.0f}) : {len(nw)} events in catalogue")
    print(f"  non-NW              : {len(other)} events in catalogue")

    captured = {}
    print("\n--- run 1: NW only ---")
    mk_nw = run_subset(config, paths["region_path"], "NW", nw, captured)
    print("\n--- run 2: non-NW only ---")
    mk_other = run_subset(config, paths["region_path"], "nonNW", other, captured)

    amp_correct.write_amp_files(mk_nw, config, paths["region_path"])
    amp_correct.write_amp_files(mk_other, config, paths["region_path"])

    keys = sorted({(n, f) for (lab, n, f) in captured})
    rows = []
    for nslc, freq in keys:
        a = captured.get(("NW", nslc, freq), [])
        b = captured.get(("nonNW", nslc, freq), [])
        m_a, se_a, n_a = robust_median_se(a)
        m_b, se_b, n_b = robust_median_se(b)
        if n_a < args.min_n or n_b < args.min_n:
            verdict = "insufficient"
            z = pct = np.nan
        else:
            denom = math.sqrt(se_a**2 + se_b**2)
            z = abs(m_a - m_b) / denom if denom > 0 else np.inf
            pct = 100.0 * abs(m_a - m_b) / ((abs(m_a) + abs(m_b)) / 2)
            if z > args.z_flag and pct > args.pct_flag:
                verdict = "DISAGREE"
            elif z > args.z_flag:
                verdict = "stat-only"   # significant but practically small
            elif pct > args.pct_flag:
                # Large difference that the z-test cannot resolve because this
                # station's own ratios scatter widely. Not evidence of
                # agreement -- evidence that the pair is uninformative.
                verdict = "wide"
            else:
                verdict = "agree"
        rows.append(dict(nslc=nslc, freq=freq, n_nw=n_a, n_other=n_b,
                         corr_nw=m_a, se_nw=se_a, corr_other=m_b, se_other=se_b,
                         z=z, pct_diff=pct, verdict=verdict))

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    analyze(rows, config["ref_sta"], mk_nw, mk_other, args)
    tally = collections.Counter(r["verdict"] for r in rows)
    print(f"\n=== comparison: NW (method {mk_nw}) vs non-NW (method {mk_other}) ===")
    print(f"pairs compared: {sum(1 for r in rows if r['verdict'] != 'insufficient')}"
          f"  (skipped {tally['insufficient']} with n < {args.min_n} in a subset)")
    print(f"verdicts: {dict(tally)}")
    print(f"\n{'NSLC':<18}{'freq':>6}{'n_NW':>6}{'n_oth':>6}{'corr_NW':>10}{'corr_oth':>10}"
          f"{'z':>8}{'%diff':>8}  verdict")
    for r in sorted(rows, key=lambda x: (-(x["z"] if np.isfinite(x["z"]) else -1))):
        if r["verdict"] == "insufficient":
            continue
        print(f"{r['nslc']:<18}{r['freq']:>6}{r['n_nw']:>6}{r['n_other']:>6}"
              f"{r['corr_nw']:>10.3f}{r['corr_other']:>10.3f}{r['z']:>8.1f}"
              f"{r['pct_diff']:>8.1f}  {r['verdict']}")
    print(f"\nwrote {args.out}")
    bad = [r for r in rows if r["verdict"] == "DISAGREE"]
    print(f"\nVERDICT: {'FAIL -- ' + str(len(bad)) + ' pairs disagree' if bad else 'PASS -- no pair disagrees beyond scatter'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
