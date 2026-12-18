"""v3 (the production detector) against v13 run as a continuous detector (daily_detection_gpu.py --weights v13
--velocity) on the same 16 usable RCS + LO2 days (8 in 2019-21, 8 in 2023-25; det_compare_days.txt), every station:
  counts:  detections per station-day by class, per era, for both models; RCS and LO2 apart; stations present in
           both eras ("old") apart from the rest, to see whether network growth adds a different kind of detection,
  match:   per station, each v3 detection paired with the v13 detection whose peak is nearest within +-DT s;
           v3 class x v13 class (or none), per era.
If v3 su that v13 calls px (or misses) grow in 2023-25, the two models part ways on the later data.

  ~/miniconda3/envs/surface/bin/python src/trends/det_compare.py
Out: data/trends/det_compare.txt / .json
"""
import os, sys, glob, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR

V3 = os.path.join(HERE, "..", "..", "data", "detection_gpu")
V13 = "/data/wsd01/ak287/trends/det_v13"
DT = 20.0
CL = ["eq", "px", "su"]


def load(root, f):
    p = os.path.join(root, os.path.basename(os.path.dirname(f)), os.path.basename(f))
    if not os.path.exists(p) or os.path.getsize(p) < 50:
        return pd.DataFrame(columns=["class", "t", "snr"])
    d = pd.read_csv(p, usecols=["class", "peak_time", "snr"])
    d["t"] = pd.to_datetime(d.peak_time, utc=True).astype("int64") / 1e9
    return d.sort_values("t").reset_index(drop=True)


def main():
    files = sorted(glob.glob(os.path.join(V13, "20*", "*_events.csv")))
    rows, pairs = [], []
    for f in files:
        ns = os.path.basename(f).split("_")[0]
        day = pd.Timestamp(os.path.basename(f).split("_")[1])
        a, b = load(V3, f), load(V13, f)
        era = "2019-21" if day.year <= 2021 else "2023-25"
        rows.append(dict(ns=ns, day=day, era=era, **{f"v3_{c}": int((a["class"] == c).sum()) for c in CL},
                         **{f"v13_{c}": int((b["class"] == c).sum()) for c in CL}))
        bt, used = b.t.to_numpy(), np.zeros(len(b), bool)
        for r in a.itertuples():
            i = np.searchsorted(bt, r.t)
            c = [j for j in (i - 1, i) if 0 <= j < len(bt) and not used[j] and abs(bt[j] - r.t) <= DT]
            if c:
                j = min(c, key=lambda j: abs(bt[j] - r.t)); used[j] = True
                pairs.append((ns, era, r._1, b["class"].iat[j]))
            else:
                pairs.append((ns, era, r._1, "none"))
    S, M = pd.DataFrame(rows), pd.DataFrame(pairs, columns=["ns", "era", "v3", "v13"])
    sta = S.groupby("era").ns.apply(set)
    old = sta["2019-21"] & sta["2023-25"]
    S["group"] = np.where(S.ns.isin(["UW.RCS", "UW.LO2"]), S.ns, np.where(S.ns.isin(old), "old stations", "new/other stations"))
    M["group"] = np.where(M.ns.isin(["UW.RCS", "UW.LO2"]), M.ns, np.where(M.ns.isin(old), "old stations", "new/other stations"))
    T = [f"station-days {len(S)}; stations 2019-21 {len(sta['2019-21'])}, 2023-25 {len(sta['2023-25'])}, in both {len(old)}",
         "new in 2023-25: " + ", ".join(sorted(sta["2023-25"] - sta["2019-21"])),
         "gone after 2021: " + ", ".join(sorted(sta["2019-21"] - sta["2023-25"]))]
    out = {}
    T.append("\n1. detections per station-day by class: v3 eq/px/su | v13 eq/px/su   (su share v3 -> v13)")
    for g in ["UW.RCS", "UW.LO2", "old stations", "new/other stations"]:
        for e, h in S[S.group == g].groupby("era"):
            v3, v13 = [h[f"v3_{c}"].mean() for c in CL], [h[f"v13_{c}"].mean() for c in CL]
            out[f"{g} {e}"] = dict(n=len(h), v3=[round(x, 2) for x in v3], v13=[round(x, 2) for x in v13])
            T.append(f"  {g:18s} {e} (n={len(h):3d}): v3 " + "/".join(f"{x:.1f}" for x in v3) + "  | v13 " + "/".join(f"{x:.1f}" for x in v13)
                     + f"   su share {v3[2] / max(sum(v3), 1e-9):.2f} -> {v13[2] / max(sum(v13), 1e-9):.2f}")
    T.append("\n2. what v13 calls the v3 su detections (share; none = no v13 detection within +-20 s)")
    for g in ["UW.RCS", "UW.LO2", "old stations", "new/other stations"]:
        for e, h in M[(M.group == g) & (M.v3 == "su")].groupby("era"):
            v = h.v13.value_counts(normalize=True).reindex(CL + ["none"], fill_value=0).round(3)
            out[f"match {g} {e}"] = dict(n=len(h), **v.to_dict())
            T.append(f"  {g:18s} {e} (n={len(h):5d}): " + "  ".join(f"{k} {x:.2f}" for k, x in v.items()))
    T.append("\n3. same, v3 px and v3 eq detections (all stations)")
    for c in ["px", "eq"]:
        for e, h in M[M.v3 == c].groupby("era"):
            v = h.v13.value_counts(normalize=True).reindex(CL + ["none"], fill_value=0).round(3)
            T.append(f"  v3 {c} {e} (n={len(h):5d}): " + "  ".join(f"{k} {x:.2f}" for k, x in v.items()))
    open(os.path.join(TR, "det_compare.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "det_compare.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
