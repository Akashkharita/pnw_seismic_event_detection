"""What are the catalog px that are not blasts? Waveforms and spectrograms for a by-eye review (validate_final.py: by the
clock only ~1/4 of the 22k catalog px look like blasts; ~10% coincide with regional / teleseismic P arrivals).

Groups (catalog events labelled px by the deployed model, 2010-2022 so pnwstore has the data), N_<group> each:
  px_pnsn   PNSN px 20-100 km the model calls px (the reference: real blasts)
  px_night  local 22:00-04:59, not within 10 min after a ComCat regional (100-800 km, M >= 2) or global M >= 5 P arrival
  px_near   loudest stations near the summit (top_d_summit <= 8 km): a blast there is impossible; same far-quake filter
  px_far    within -15 .. +600 s of such a P arrival (validate_final far_eq_arrivals.csv)
Times are relative to the catalog onset tref; station distances are from the summit (no source location).

    ~/miniconda3/envs/surface/bin/python src/retrain/px_review.py --out /data/wsd01/ak287/px_review
Out: events.csv, wave/<id>.npz, fig/<id>.png, spectra.npy
"""
import os, sys, argparse
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from pick_summit import SUMMIT, SR, fetch_one                     # noqa: E402
from summit_eq_review import picks_for, plot_one                  # noqa: E402

N = dict(px_pnsn=15, px_night=20, px_near=15, px_far=10)
V = "/data/wsd01/ak287/validate"


def sample(out):
    L = pd.read_pickle("/data/wsd01/ak287/live/labels.pkl")
    L = L[L.id.notna() & (L.label == "px")].copy()
    L["ts"] = pd.to_datetime(L.tref, utc=True, format="ISO8601").astype("int64") / 1e9
    L = L[L.day < "2023"]
    A = np.sort(pd.read_csv(os.path.join(V, "far_eq_arrivals.csv")).arr.values)
    i = np.searchsorted(A, L.ts.values - 600); far = np.zeros(len(L), bool)
    for s in range(6):
        j = np.clip(i + s, 0, len(A) - 1); d = L.ts.values - A[j]; far |= (d >= -15) & (d <= 600)
    L["far"] = far
    M = pd.read_csv(os.path.join(V, "matches_pnsn.csv"))
    pn = set(M[(M.cls == "px") & (M.label == "px")].cat_id)
    night = (L.local_hour >= 22) | (L.local_hour <= 4)
    sel = dict(px_pnsn=L.id.isin(pn), px_night=night & ~L.far & ~L.id.isin(pn),
               px_near=(L.top_d_summit <= 8) & ~L.far & ~L.id.isin(pn), px_far=L.far & ~L.id.isin(pn))
    E = pd.concat([L[k].sample(min(N[g], k.sum()), random_state=0).assign(group=g) for g, k in sel.items()])
    E = E.assign(catalog_id=E.id, t0=E.tref, tref_cat=E.tref, lat=SUMMIT[0], lon=SUMMIT[1])
    E["id"] = E.group + "_" + E.catalog_id
    E = E.sort_values(["group", "tref"])
    E.to_csv(os.path.join(out, "events.csv"), index=False)
    print(E.group.value_counts().to_dict())
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/data/wsd01/ak287/px_review")
    ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    for s in ["wave", "fig"]:
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
    f = os.path.join(a.out, "events.csv")
    E = pd.read_csv(f) if os.path.exists(f) else sample(a.out)
    with get_context("spawn").Pool(a.procs) as p:
        p.map(fetch_one, [(r, a.out) for r in E[["id", "tref"]].to_dict("records")], chunksize=1)
    pk = picks_for(E)
    with get_context("spawn").Pool(a.procs) as p:
        R = p.map(plot_one, [(r, pk[pk.id == r["id"]], a.out) for r in E.to_dict("records")], chunksize=1)
    sp = {i: s for i, s in R if s is not None}
    fr = np.fft.rfftfreq(2048, 1 / SR)
    lo, hi = (fr >= 1) & (fr < 3), (fr >= 8) & (fr < 16)
    E["FI"] = E.id.map({i: np.log10(s[hi].mean() / s[lo].mean()) for i, s in sp.items()})
    E["has_fig"] = E.id.map(lambda i: os.path.exists(os.path.join(a.out, "fig", f"{i}.png")))
    E.to_csv(f, index=False)
    np.save(os.path.join(a.out, "spectra.npy"), {g: np.array([sp[i] for i in E[E.group == g].id if i in sp]) for g in N}, allow_pickle=True)
    print(E.groupby("group").agg(n=("id", "size"), figs=("has_fig", "sum"), FI=("FI", "median"), p_px=("p_px", "median"),
                                 top_d=("top_d_summit", "median"), n_snr10=("n_snr10", "median")))


if __name__ == "__main__":
    main()
