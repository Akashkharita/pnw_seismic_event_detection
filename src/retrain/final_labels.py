"""Final catalog labels: the deployed event model's labels (live labels) with the px clean-up applied (px_clean.py,
user-approved 2026-11-09).

  far_quake  catalog onset within FAR_LO .. FAR_HI s of a ComCat regional (100-800 km, M >= 2) or global (M >= 5) P
             arrival (validate_final far_eq_arrivals.csv); set for every event, informational except for px
  label      model label, except a model px becomes
               px       p_blast >= BLAST_CUT and not far_quake (by the clock ~94% blasts; keeps ~70% of PNSN px)
               far_eq   far_quake (regional / teleseismic earthquake)
               noise    the rest (mostly incoherent noise or single-station transients, px_review.py)
  label_model, p_eq / p_px / p_su (model), p_blast (px only, out-of-fold by year), conf (max model probability)

    ~/miniconda3/envs/surface/bin/python src/retrain/final_labels.py
Out: /data/wsd01/ak287/final/labels.pkl, labels.csv.gz
"""
import os
import numpy as np, pandas as pd

OUT = "/data/wsd01/ak287/final"
BLAST_CUT = 0.9
FAR_LO, FAR_HI = -15, 90


def far_flag(ts):
    A = np.sort(pd.read_csv("/data/wsd01/ak287/validate/far_eq_arrivals.csv").arr.values)
    i = np.searchsorted(A, ts - FAR_HI); far = np.zeros(len(ts), bool)
    for s in range(8):
        j = np.clip(i + s, 0, len(A) - 1); d = ts - A[j]; far |= (d >= FAR_LO) & (d <= FAR_HI)
    return far


def main():
    os.makedirs(OUT, exist_ok=True)
    L = pd.read_pickle("/data/wsd01/ak287/live/labels.pkl")
    L = L[L.id.notna() & (L.day < "2026-01-01")].copy()
    ts = pd.to_datetime(L.tref, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    L["far_quake"] = far_flag(ts)
    S = pd.read_csv("/data/wsd01/ak287/px_fix/px_scores.csv")[["id", "p_blast"]]
    L = L.merge(S, on="id", how="left")
    L["label_model"] = L.label
    px = L.label_model == "px"
    L.loc[px, "label"] = np.where(L.far_quake[px], "far_eq", np.where(L.p_blast[px] >= BLAST_CUT, "px", "noise"))
    L["conf"] = L[["p_eq", "p_px", "p_su"]].max(1)
    cols = ["id", "tref", "day", "label", "label_model", "p_eq", "p_px", "p_su", "conf", "p_blast", "far_quake",
            "n_sta", "n_snr10", "top_d_summit", "local_hour", "weekday", "v2_label"]
    L = L[cols].sort_values("tref").reset_index(drop=True)
    L.to_pickle(os.path.join(OUT, "labels.pkl"))
    L.to_csv(os.path.join(OUT, "labels.csv.gz"), index=False)
    print(len(L), "events;", L.label.value_counts().to_dict())
    print("far_quake share by model label:", L.groupby("label_model").far_quake.mean().round(4).to_dict())
    work = L.local_hour.between(8, 16) & (L.weekday < 5)
    print("work-hours share by final label:", L.assign(w=work).groupby("label").w.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
