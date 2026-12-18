"""Check 3 for the sensor-stable trend: is the 15-year factor carried by one or two years?

From the per-year rates in data/trends/pair_trend.json (src/trends/pair_trend.py), for each count:
  - the factor with all years (log-linear fit, as old_trend.factor),
  - leave-one-year-out: the factor with each year dropped, its min and max and which year moves it most,
  - leave-two-out: min and max over every pair of years dropped,
  - Theil-Sen slope (median of all pairwise slopes; one odd year cannot move it much),
  - the first-5 vs last-5 years mean ratio (2010-14 vs 2021-25), no fit at all.

  ~/miniconda3/envs/surface/bin/python src/trends/robust_check.py
Out: data/trends/robust_check.txt / .json
"""
import os, json, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.path.join(HERE, "..", "..", "data", "trends")
KEYS = ["su_LO2_complete", "su_LO2_M0.5", "su_LO2_M1", "su_x20", "su_x30",
        "eq_LO2_complete", "eq_LO2_M0.5", "eq_LO2_M1", "eq_x20", "pnsn_M1", "px_LO2_complete"]


def fit(y, r):
    return float(np.exp(15 * np.polyfit(y, np.log(r), 1)[0]))


def theil_sen(y, r):
    lr = np.log(r)
    s = [(lr[j] - lr[i]) / (y[j] - y[i]) for i, j in itertools.combinations(range(len(y)), 2)]
    return float(np.exp(15 * np.median(s)))


def main():
    R = json.load(open(os.path.join(TR, "pair_trend.json")))["rates"]
    out, T = {}, ["15-year factor per count: all years | leave-one-out min-max (year that moves it most) | leave-two-out min-max | "
                  "Theil-Sen | mean 2021-25 / mean 2010-14"]
    for k in KEYS:
        d = {int(a): b for a, b in R[k].items() if b}
        y = np.array(sorted(d)); r = np.array([d[a] for a in y])
        f = fit(y, r)
        loo = {int(y[i]): fit(np.delete(y, i), np.delete(r, i)) for i in range(len(y))}
        far = max(loo, key=lambda a: abs(np.log(loo[a] / f)))
        l2 = [fit(np.delete(y, [i, j]), np.delete(r, [i, j])) for i, j in itertools.combinations(range(len(y)), 2)]
        ts = theil_sen(y, r)
        ratio = float(r[y >= 2021].mean() / r[y <= 2014].mean())
        out[k] = dict(f=round(f, 2), loo=dict(lo=round(min(loo.values()), 2), hi=round(max(loo.values()), 2), year=far, f_year=round(loo[far], 2)),
                      l2o=dict(lo=round(min(l2), 2), hi=round(max(l2), 2)), theil_sen=round(ts, 2), last5_first5=round(ratio, 2))
        o = out[k]
        T.append(f"  {k:16s} x{o['f']:<5} | LOO {o['loo']['lo']}-{o['loo']['hi']} (drop {far}: x{o['loo']['f_year']}) | "
                 f"L2O {o['l2o']['lo']}-{o['l2o']['hi']} | TS x{o['theil_sen']} | 21-25/10-14 x{o['last5_first5']}")
    open(os.path.join(TR, "robust_check.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "robust_check.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
