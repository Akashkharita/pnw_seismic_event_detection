"""Which catalog px are blasts? A blast-vs-not score inside the px label (px_review.py: most non-blast px are noise or
regional / teleseismic quakes). Diagnostic first; nothing is relabelled here.

Far quakes: catalog onset within FAR_LO .. FAR_HI s of a ComCat P arrival (validate_final far_eq_arrivals.csv).
Blast score: positives = catalog px matched to PNSN px; negatives = catalog px at night (local 20:00-05:59), which by
the PNSN px clock are ~all non-blasts. Features: the 21 deployed features + n_sta (no time of day, weekday or year).
Out-of-fold by year (5 folds). Fair check on the daytime px, which no negative came from: blasts are weekday work,
so the weekend share of daytime px kept should fall from ~2/7 (no clock) toward the PNSN px value.

    ~/miniconda3/envs/surface/bin/python src/retrain/px_clean.py
In: /data/wsd01/ak287/px_fix/px_table.pkl (px_feats.pkl + labels + PNSN matches). Out: px_fix/px_scores.csv
"""
import numpy as np, pandas as pd

FIX = "/data/wsd01/ak287/px_fix"
COLS = ["q_eq_mean", "q_eq_vote", "q_px_mean", "q_px_vote", "q_su_mean", "q_su_vote", "q_eq_top3", "q_px_top3", "q_su_top3",
        "top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness",
        "p_corr", "n_sta"]
FAR_LO, FAR_HI = -15, 90


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    X = pd.read_pickle(f"{FIX}/px_table.pkl").reset_index(drop=True)
    A = np.sort(pd.read_csv("/data/wsd01/ak287/validate/far_eq_arrivals.csv").arr.values)
    i = np.searchsorted(A, X.ts.values - FAR_HI); far = np.zeros(len(X), bool)
    for s in range(6):
        j = np.clip(i + s, 0, len(A) - 1); d = X.ts.values - A[j]; far |= (d >= FAR_LO) & (d <= FAR_HI)
    X["far"] = far
    null = np.zeros(len(X), bool); t2 = X.ts.values + 5400; i = np.searchsorted(A, t2 - FAR_HI)
    for s in range(6):
        j = np.clip(i + s, 0, len(A) - 1); d = t2 - A[j]; null |= (d >= FAR_LO) & (d <= FAR_HI)
    night = (X.local_hour >= 20) | (X.local_hour <= 5)
    day = X.local_hour.between(8, 16)
    wkend = X.weekday >= 5
    print(f"far quake ({FAR_LO}..+{FAR_HI} s): px {X.far.mean():.3f} (chance {null.mean():.3f}), PNSN px {X.far[X.pnsn].mean():.3f}")
    y = np.where(X.pnsn, 1, np.where(night & ~X.far, 0, -1))
    fold = X.year.map({yr: k % 5 for k, yr in enumerate(sorted(X.year.unique()))}).to_numpy()
    oof = np.zeros(len(X))
    for k in range(5):
        tr = (fold != k) & (y >= 0)
        w = 1 / pd.Series(y[tr]).map(pd.Series(y[tr]).value_counts()).to_numpy()
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=0).fit(X.loc[tr, COLS], y[tr], sample_weight=w)
        oof[fold == k] = m.predict_proba(X.loc[fold == k, COLS])[:, 1]
    X["p_blast"] = oof
    lab = y >= 0
    print(f"positives (PNSN px) {int((y == 1).sum())}, negatives (night px) {int((y == 0).sum())}; out-of-fold AUC {roc_auc_score(y[lab], oof[lab]):.3f}")
    pn = X[X.pnsn]
    print(f"PNSN px weekend share in daytime: {wkend[X.pnsn & day].mean():.3f} (no clock 0.286)")
    D = X[day & ~X.pnsn & ~X.far]
    print(f"\ndaytime non-PNSN px, not far ({len(D)}): weekend share by p_blast cut (lower = more blasts)")
    for c in [0, .3, .5, .7, .9, .97]:
        k = D.p_blast >= c
        print(f"  p_blast >= {c:.2f}: kept {k.sum():6d}, weekend {wkend[D.index][k].mean():.3f}; PNSN px kept {np.mean(pn.p_blast >= c):.3f}")
    print("\nall px, work-hours share by p_blast (blasts ~0.92, no clock 0.268):")
    for c in [0, .5, .7, .9]:
        k = (X.p_blast >= c) & ~X.far
        print(f"  not far & p_blast >= {c:.2f}: n {k.sum():6d}  work {(day & ~wkend)[k].mean():.3f}")
    X[["id", "p_blast"]].to_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/ch7/px_scores_check.csv", index=False)


if __name__ == "__main__":
    main()
