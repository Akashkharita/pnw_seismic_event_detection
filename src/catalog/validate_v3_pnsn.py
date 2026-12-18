"""catalog_v3 against PNSN (3 Dec 2026): the same check as the final (v2) catalog (scratchpad v1pnsn/pnsn_match.py, ch10
slides), so the two can be compared.

PNSN events in the Rainier region (validate/matches_pnsn.csv: eq <= 75 km, px 20-100 km, su <= 20 km from the summit),
expected catalog time t0 + tt (P travel time for eq/px, 0 for su). Match = nearest catalog onset within [LO, HI] s of it
(v3: onset_utc; v2: tref). Chance = match rate at the same times shifted by SHIFTS s (same time of day and era).
  found      chance-corrected: (match rate - chance) / (1 - chance)
  right      among matched: catalog label == PNSN type (eq rows: eq, su rows: su, px rows: px)
Rows eq_in (eq <= 22 km), eq_out (22-75 km), px, su; periods 2010-20 / 2021-25 (QuakeXNet trained on PNSN events up to
2020, so 2021-25 is out of sample); v3 also per tier (A: >= 5 of the core 8, B: >= 5 of 16, C: 3-4 of 16).
Windows: MAIN (-15, +30) as for v2, and WIDE (-30, +60); the dt distribution (v3 onset - expected, nearest within
+-120 s) per type is reported to check the window.
  ~/miniconda3/envs/surface/bin/python src/catalog/validate_v3_pnsn.py
Out: /data/wsd01/ak287/validate/v3_pnsn.json, v3_pnsn_matches.csv
"""
import json
import numpy as np, pandas as pd

V = "/data/wsd01/ak287/validate"
MAIN, WIDE, SHIFTS = (-15, 30), (-30, 60), (-3000, -1700, 1700, 3000)
ROWS = ["eq_in", "eq_out", "px", "su"]


def sec(s):
    return pd.to_datetime(s, utc=True, format="ISO8601").values.astype("datetime64[ns]").astype("int64") / 1e9


def pnsn():
    m = pd.read_csv(f"{V}/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t0", "tt", "dist", "mag", "year"])
    reg = ((m.etype == "eq") & (m.dist <= 75)) | ((m.etype == "px") & m.dist.between(20, 100)) | ((m.etype == "su") & (m.dist <= 20))
    m = m[reg & m.year.between(2010, 2025)].copy()
    m["exp"] = sec(m.t0) + m.tt.to_numpy()
    m["row"] = np.where(m.etype == "eq", np.where(m.dist <= 22, "eq_in", "eq_out"), m.etype)
    m["period"] = np.where(m.year <= 2020, "2010-20", "2021-25")
    return m.reset_index(drop=True)


def nearest(tc, e, lo, hi):
    i0, i1 = np.searchsorted(tc, e + lo), np.searchsorted(tc, e + hi, side="right"); out = np.full(len(e), -1)
    for k in np.where(i1 > i0)[0]:
        out[k] = i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - e[k])))
    return out


def match(m, C, win, tag):
    """C: catalog with tc (s), label, tier (optional), sorted by tc."""
    tc = C.tc.to_numpy(); e = m.exp.to_numpy()
    b = nearest(tc, e, *win)
    out = m.copy(); ok = b >= 0
    out[f"{tag}_label"] = np.where(ok, C.label.to_numpy()[np.maximum(b, 0)], "missed")
    if "tier" in C:
        out[f"{tag}_tier"] = np.where(ok, C.tier.to_numpy()[np.maximum(b, 0)], None)
    out[f"{tag}_dt"] = np.where(ok, tc[np.maximum(b, 0)] - e, np.nan)
    out[f"{tag}_chance"] = np.mean([nearest(tc, e + s, *win) >= 0 for s in SHIFTS], axis=0)
    return out


def summary(M, tag, by):
    r = {}
    for key, g in M.groupby(by):
        f = (g[f"{tag}_label"] != "missed").mean(); ch = g[f"{tag}_chance"].mean()
        mt = g[g[f"{tag}_label"] != "missed"]
        r[" | ".join(map(str, key if isinstance(key, tuple) else (key,)))] = dict(
            n=len(g), found_raw=round(f, 3), chance=round(ch, 3), found=round((f - ch) / (1 - ch), 3),
            right=round(float((mt[f"{tag}_label"] == mt.etype).mean()), 3) if len(mt) else None,
            as_=mt[f"{tag}_label"].value_counts(normalize=True).round(3).to_dict())
    return r


def main():
    m = pnsn()
    C3 = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "label", "tier"])
    C3["tc"] = sec(C3.onset_utc); C3 = C3.sort_values("tc").reset_index(drop=True)
    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref"]]
    lab = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label"])
    C2 = L.merge(lab, on="id"); C2["tc"] = sec(C2.tref); C2 = C2.sort_values("tc").reset_index(drop=True)
    res = dict(n_pnsn=m.row.value_counts().to_dict(), catalog_n=dict(v3=len(C3), v2=len(C2)))
    # dt distribution to check the window
    D = match(m, C3, (-120, 120), "w"); D2 = match(m, C2, (-120, 120), "w")
    res["dt_v3_pm120"] = {r: np.round(np.nanpercentile(g.w_dt, [10, 25, 50, 75, 90]), 1).tolist() for r, g in D.groupby("row")}
    res["dt_v2_pm120"] = {r: np.round(np.nanpercentile(g.w_dt, [10, 25, 50, 75, 90]), 1).tolist() for r, g in D2.groupby("row")}
    for wn, win in [("main", MAIN), ("wide", WIDE)]:
        M = match(match(m, C3, win, "v3"), C2, win, "v2")
        res[wn] = dict(v3=summary(M, "v3", ["row", "period"]), v2=summary(M, "v2", ["row", "period"]))
        if wn == "main":
            Mt = M[M.v3_label != "missed"]
            res["main"]["v3_by_tier"] = {f"{r} | {t}": dict(n=len(g), right=round(float((g.v3_label == g.etype).mean()), 3), as_=g.v3_label.value_counts(normalize=True).round(3).to_dict())
                                         for (r, t), g in Mt.groupby(["row", "v3_tier"])}
            res["main"]["v3_tier_share_of_matched"] = Mt.groupby("row").v3_tier.value_counts(normalize=True).round(3).unstack().to_dict("index")
            res["main"]["found_raw_minus_chance_by_mag"] = {f"{r} | {k}": {mb: round(float((x[f"{k}_label"] != "missed").mean() - x[f"{k}_chance"].mean()), 3)
                                                                       for mb, x in g.assign(mb=pd.cut(g.mag, [-2, 0.5, 1, 1.5, 9]).astype(str)).groupby("mb")}
                                                             for r, g in M.groupby("row") for k in ("v3", "v2")}
            M.to_csv(f"{V}/v3_pnsn_matches.csv", index=False)
    json.dump(res, open(f"{V}/v3_pnsn.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
