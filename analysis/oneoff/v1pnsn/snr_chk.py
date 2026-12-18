exec(open("wave_figs.py").read().split("def pick(")[0])
import numpy as np
for g, *_ in GRP:
    s = np.array([r["snr"] for r in D[g]]); print(g, "SNR median", round(np.median(s), 1), "IQR", np.percentile(s, [25, 75]).round(1))
# SNR-matched comparison: restrict all groups to SNR 10-40 and recompute dur, fi medians
for g, *_ in GRP:
    rr = [r for r in D[g] if 10 <= r["snr"] <= 40]
    print(g, "SNR 10-40: n", len(rr), "dur", round(np.median([r["dur"] for r in rr]), 2), "rise", round(np.median([r["rise"] for r in rr]), 2), "fi", round(np.median([r["fi"] for r in rr]), 3), "snr", round(np.median([r["snr"] for r in rr]), 1))
