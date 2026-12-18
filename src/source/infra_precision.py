"""How well does infrasound tell mass movements from quakes? Precision, recall and likelihood ratios (8 Dec 2026).

References with infrasound array coverage (2020+; audit/esec_nps/infra_events.csv from esec_nps_sep.py: per event, the
number of arrays with a Bartlett-beam detection above the pre-event F threshold from the source direction ('see'), from the
opposite direction ('see_opp', a no-source null) and in the pre-event noise window ('see_noise')).
Mass movement (MM) = rockfall, ice fall, snow avalanche, debris flow; quake = icequake, summit LF; noise refs dropped.
Flags, fixed before looking (one family, all reported):
  any        see >= 1
  two        see >= 2
  two_clean  see >= 2 and see_noise == 0           (no detection in the noise window either)
  half       frac >= 0.5                            (at least half of the operating arrays)
Per flag: recall per class (Wilson 95% CI), false-positive rate on quakes, the same flag on the opposite-direction null
('see_opp'), positive and negative likelihood ratios (LR+ = recall_MM / FPR_quake, LR- = (1-recall_MM) / (1-FPR_quake);
prevalence-free), precision at the reference mix and at a 10% / 2.7% MM prior (catalog step-1 share), and splits by wind
(ERA5 24-h wind percentile <= 0.5 vs > 0.5) and season.
  ~/miniconda3/envs/surface/bin/python src/source/infra_precision.py
Out: W/audit/infra_precision/result.json
"""
import os, json
import numpy as np, pandas as pd
import snow_location as SL
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/infra_precision"
MM = ["rockfall", "ice fall", "snow avalanche", "debris flow"]; Q = ["icequake", "summit LF"]


def wilson(k, n):
    if n == 0:
        return [None, None, None]
    p = k / n; z = 1.96; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(max(0, c - h), 3), round(min(1, c + h), 3)]


def flags(I, see="see"):
    return {"any": I[see] >= 1, "two": I[see] >= 2, "two_clean": (I[see] >= 2) & (I.see_noise == 0),
            "half": (I[see] / I.n_arr.replace(0, np.nan)) >= 0.5}


def table(I):
    out = {}
    y = I.group.isin(MM).values
    for name, f in flags(I).items():
        f = f.fillna(False).values; fo = flags(I, "see_opp")[name].fillna(False).values
        r = {g: wilson(int(f[(I.group == g).values].sum()), int((I.group == g).sum())) for g in MM + Q}
        rec = f[y].mean(); fpr = f[~y].mean()
        r["recall_MM"] = wilson(int(f[y].sum()), int(y.sum())); r["fpr_quake"] = wilson(int(f[~y].sum()), int((~y).sum()))
        r["opposite_dir_null_MM"] = wilson(int(fo[y].sum()), int(y.sum())); r["opposite_dir_null_quake"] = wilson(int(fo[~y].sum()), int((~y).sum()))
        lrp = rec / fpr if fpr > 0 else float("inf"); lrn = (1 - rec) / (1 - fpr)
        r["LR_plus"] = round(lrp, 2); r["LR_minus"] = round(lrn, 2)
        post = lambda pr: round(pr * lrp / (pr * lrp + 1 - pr), 3) if np.isfinite(lrp) else 1.0
        r["precision_ref_mix"] = wilson(int(f[y].sum()), int(f.sum())) if f.sum() else None
        r["precision_prior_10pct"] = post(0.10); r["precision_prior_2.7pct"] = post(0.027)
        r["P_MM_if_silent_prior_10pct"] = round(0.1 * lrn / (0.1 * lrn + 0.9), 3)
        out[name] = r
    return out


def main():
    os.makedirs(O, exist_ok=True)
    I = pd.read_csv(f"{W}/audit/esec_nps/infra_events.csv"); I = I[I.group.isin(MM + Q)].copy()
    E = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0"]); I = I.merge(E, on="id", how="left")
    I["t"] = pd.to_datetime(I.t0, utc=True, format="ISO8601")
    print("no event time (wind unknown):", int(I.t.isna().sum()), I[I.t.isna()].group.value_counts().to_dict(), flush=True)
    w = SL.weather(); Cl = SL.Clim(w); T = SL.add_pct(I[I.t.notna()].copy(), w, Cl)
    I = I.merge(T[["id", "wind24_p"]], on="id", how="left")
    I["windy"] = I.wind24_p > 0.5; I["winter"] = pd.to_datetime(I.date).dt.month.isin([11, 12, 1, 2, 3, 4])
    res = dict(n=I.group.value_counts().to_dict(), n_arrays_median=I.groupby("group").n_arr.median().to_dict(), all=table(I))
    for k, d in (("calm", I[I.wind24_p <= 0.5]), ("windy", I[I.wind24_p > 0.5]), ("summer", I[~I.winter]), ("winter", I[I.winter])):
        res[k] = dict(n=d.group.value_counts().to_dict(), two_clean=table(d)["two_clean"], two=table(d)["two"])
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
