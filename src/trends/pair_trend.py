"""The trend counted with the two old sites whose sensors never changed: UW.RCS and UW.LO2 (both single-component EHZ,
2010-2025). FMW (3-comp 2018) and RER (3-comp 2022) became more sensitive after their upgrades (sensitivity.py), so
the 3-of-4 rule of old_trend.py favours later years; this pair does not (its catch share of PNSN eq stays flat).

  events: catalog events both RCS and LO2 detected (catalog_v2 `stations`), on days both are usable
          (station_history.py, which applies data/station_qc/bad_spans.csv). The LO2 problems first found here
          (noisy Feb-Aug 2013 and Sep 2018, deaf Oct 2018 - May 2019) are now station QC spans (gain_low / excess
          rules, station_qc.py);
  labels: sum_prob over the RCS and LO2 rows of the relabel run (v13). Both are single-component, so these rows are
          the Z-only input already (old_labels.py reproduces them exactly);
  size:   S from sizes.py drifts up ~0.4 log units 2010 -> 2019 against PNSN magnitudes (S is a median over a growing
          station set), so the main count uses the LO2 log peak amplitude alone, whose offset to PNSN M stays within
          6.18-6.32 every year: M_LO2 = c + 0.84 la (c fitted on PNSN eq <= 20 km). Cuts: completeness (largest yearly
          su mode + 0.2) and M 0.5 / M 1. S cuts (near-summit calibration) are kept for comparison;
  control: our eq with S at the PNSN M 1 equivalent against PNSN M >= 1 within 20 km on the same days, with and
          without 2025 (swarm), and the share of those PNSN eq the pair catches;
  recall: PNSN su (<= 20 km) and eq (<= 20 km) per era under the pair labels.

  ~/miniconda3/envs/surface/bin/python src/trends/pair_trend.py
Out: /data/wsd01/ak287/trends/pair_qxn.parquet (cache), data/trends/pair_trend.txt, pair_trend.json
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import factor, TR, ERAS
from old_labels import sum_prob

PAIR = ["UW.RCS", "UW.LO2"]
RELABEL = "/data/wsd01/ak287/relabel/days"
CACHE = "/data/wsd01/ak287/trends/pair_qxn.parquet"
NEAR = json.load(open(os.path.join(TR, "magnitude.json")))["cal"]["near"]
S_M1 = (1 - NEAR["a"]) / NEAR["b"]                   # S of a near-summit M 1
CUTS = {"any": None, "S-6.6": -6.6, "M1": S_M1}


def one(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "p_eq", "p_px", "p_su"])
    return q[(q.model == "v13") & q.station.isin(PAIR)].drop(columns="model")


def main():
    if not os.path.exists(CACHE):
        with Pool(16) as p:
            parts = [x for x in p.imap(one, sorted(glob.glob(os.path.join(RELABEL, "20*"))), chunksize=20) if x is not None]
        pd.concat(parts, ignore_index=True).to_parquet(CACHE, index=False)
    Q = pd.read_parquet(CACHE)
    both_rows = Q.groupby("id").station.nunique()
    Q = Q[Q.id.isin(both_rows[both_rows == 2].index)]
    L = sum_prob(Q).reset_index().rename(columns={"index": "id"})
    if "id" not in L:
        L = L.rename(columns={L.columns[0]: "id"})

    st = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    st = st[st.stations.fillna("").map(lambda x: set(PAIR) <= set(x.split(",")))]
    E = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet")[["id", "day", "S"]]
    E = E[E.id.isin(set(st.id))].merge(L[["id", "label", "score"]], on="id", how="left")
    E["dayt"] = pd.to_datetime(E.day); E["year"] = E.dayt.dt.year

    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    u = sd[sd.usable & sd.ns.isin(PAIR)].groupby("day").ns.nunique()
    days = pd.DatetimeIndex(sorted(u[u == 2].index))
    E = E[E.dayt.isin(days)]
    yrs = list(range(2010, 2026))
    nd = pd.Series(1, index=days).groupby(days.year).sum().reindex(yrs, fill_value=0)
    ok = [y for y in yrs if nd[y] >= 60]
    rate = lambda x: {y: round(float((x.year == y).sum() / nd[y]), 3) for y in ok}
    T = [f"RCS + LO2 events on days both usable (station QC spans applied): {len(E)}; labelled {E.label.notna().mean():.3f}",
         f"days per year: {json.dumps({y: int(nd[y]) for y in yrs})}",
         f"M 1 (near-summit fit) = S {S_M1:.2f}"]

    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p["dayt"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    q = p[(p.etype == "eq") & (p.dist <= 20) & (p.mag >= 1) & p.dayt.isin(days)]
    pn = {y: round(float((q.year == y).sum() / nd[y]), 3) for y in ok}
    ids = set(E.id)
    catch = {y: round(float(q[q.year == y].cat_id.isin(ids).mean()), 2) for y in ok}

    rates, fac, fac_no25 = {}, {}, {}
    for c in ["su", "eq", "px"]:
        for k, cut in CUTS.items():
            x = E[(E.label == c) & (E.S >= (cut if cut is not None else -99))]
            key = f"{c}_{k}"
            rates[key] = rate(x); fac[key] = factor(rates[key])
            fac_no25[key] = factor({y: v for y, v in rates[key].items() if y < 2025})
    rates["pnsn_M1"] = pn; fac["pnsn_M1"] = factor(pn); fac_no25["pnsn_M1"] = factor({y: v for y, v in pn.items() if y < 2025})
    T.append("\ncatch share of PNSN M>=1 <= 20 km: " + " ".join(f"{y % 100:02d}:{v}" for y, v in catch.items()))
    T.append("\nper day, 15-year factor [90% range] | without 2025")
    for k in rates:
        f, g = fac[k], fac_no25[k]
        T.append(f"  {k:9s} x{f['f']} [{f['lo']}-{f['hi']}] | x{g['f']} [{g['lo']}-{g['hi']}]   " + " ".join(f"{y % 100:02d}:{v}" for y, v in rates[k].items()))

    m = p[p.cat_id.notna() & (((p.etype == "eq") & (p.dist <= 20)) | (p.cls == "su"))][["cat_id", "cls", "dist"]]
    m = m[(m.cls != "su") | (m.dist <= 20)].merge(E[["id", "label", "year"]], left_on="cat_id", right_on="id")
    acc = {}
    T.append("\nPNSN recall per era under the pair labels")
    for era, (a, b) in ERAS.items():
        g = m[m.year.between(a, b)]
        acc[era] = {c: dict(n=int((g.cls == c).sum()), recall=round(float((g.label[g.cls == c] == c).mean()), 3)) for c in ["su", "eq"]}
        T.append(f"  {era}: " + "  ".join(f"{c} n={v['n']} {v['recall']}" for c, v in acc[era].items()))
    # size drift of S, and the LO2-amplitude size
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp"])
    A = A[A.station.astype(str) == "UW.LO2"]
    E = E.merge(A.assign(la=np.log10(A.amp.astype(float)))[["id", "la"]], on="id", how="left")
    k = p[(p.etype == "eq") & (p.dist <= 20) & p.cat_id.notna()].merge(E[["id", "S", "la"]], left_on="cat_id", right_on="id")
    c = float(np.median(k.mag - 0.84 * k.la))
    drift = dict(S=k.assign(r=k.S - (k.mag - NEAR["a"]) / NEAR["b"]).groupby("year").r.median().round(2).to_dict(),
                 LO2=k.assign(r=k.mag - 0.84 * k.la).groupby("year").r.median().round(2).to_dict())
    T.append("\nsize drift against PNSN M (eq <= 20 km), per year: S - S(M) and M - 0.84 la_LO2")
    T.append("  S:   " + " ".join(f"{y % 100:02d}:{v}" for y, v in drift["S"].items()))
    T.append("  LO2: " + " ".join(f"{y % 100:02d}:{v}" for y, v in drift["LO2"].items()))
    mode = {}
    for y in ok:
        h, e = np.histogram(E.la[(E.label == "su") & (E.year == y)].dropna(), bins=np.arange(-8.5, -4, 0.05))
        mode[y] = round(float(e[h.argmax()] + 0.025), 2)
    LCUT = {"complete": max(mode.values()) + 0.2, "M0.5": (0.5 - c) / 0.84, "M1": (1 - c) / 0.84}
    T.append(f"\nLO2 size: M = {c:.2f} + 0.84 la; su mode per year {json.dumps(mode)}; cuts " + json.dumps({k_: round(v, 2) for k_, v in LCUT.items()}))
    for cl in ["su", "eq", "px"]:
        for kk, cut in LCUT.items():
            key = f"{cl}_LO2_{kk}"
            rates[key] = rate(E[(E.label == cl) & (E.la >= cut)]); fac[key] = factor(rates[key])
            fac_no25[key] = factor({y: v for y, v in rates[key].items() if y < 2025})
            f, g = fac[key], fac_no25[key]
            T.append(f"  {key:16s} x{f['f']} [{f['lo']}-{f['hi']}] | x{g['f']} [{g['lo']}-{g['hi']}]   " + " ".join(f"{y % 100:02d}:{v}" for y, v in rates[key].items()))
    # cross-check that does not use LO2's detector: events RCS detected and LO2 recorded at >= XSNR dB
    st2 = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations", "t"])
    st2["id"] = "v2_" + st2.event_id.astype(str)
    st2 = st2[st2.stations.fillna("").map(lambda x: "UW.RCS" in x.split(","))]
    st2["dayt"] = pd.to_datetime(st2.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize(); st2["year"] = st2.dayt.dt.year
    A2 = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "snr_db"])
    A2 = A2[A2.station.astype(str) == "UW.LO2"]
    X2 = st2.merge(A2[["id", "snr_db"]], on="id").merge(L[["id", "label"]], on="id")
    X2 = X2[X2.dayt.isin(days)]
    T.append("\ncross-check without LO2's detector: RCS detected, LO2 recorded at >= 20 / 30 dB (labels from RCS + LO2)")
    for cl in ["su", "eq"]:
        for thr in (20, 30):
            key = f"{cl}_x{thr}"
            rates[key] = rate(X2[(X2.label == cl) & (X2.snr_db >= thr)]); fac[key] = factor(rates[key])
            fac_no25[key] = factor({y: v for y, v in rates[key].items() if y < 2025})
            f, g = fac[key], fac_no25[key]
            T.append(f"  {key:9s} x{f['f']} [{f['lo']}-{f['hi']}] | x{g['f']} [{g['lo']}-{g['hi']}]   " + " ".join(f"{y % 100:02d}:{v}" for y, v in rates[key].items()))
    json.dump(dict(days={y: int(nd[y]) for y in yrs}, ok_years=ok, rates=rates, factors=fac, factors_no2025=fac_no25, catch=catch,
                   recall=acc, s_m1=S_M1, drift=drift, lo2_c=c, lo2_cuts=LCUT, lo2_mode=mode),
              open(os.path.join(TR, "pair_trend.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    open(os.path.join(TR, "pair_trend.txt"), "w").write("\n".join(T))
    print("\n".join(T))


if __name__ == "__main__":
    main()
