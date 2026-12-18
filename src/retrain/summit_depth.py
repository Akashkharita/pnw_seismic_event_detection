"""Can our own picks put a depth on summit events, so deep small earthquakes are not called su? Diagnostic.

lf_flag.py / summit_eq_review: the PNSN summit eq the deployed model calls su above sea level look like su (likely PNSN
mislabels); the ones below sea level are the real confusion. A surface event and an earthquake a few km down differ
in where the source is, so locate each event in 3-D from the relabel run's picks (picks.csv: volpick P and S maxima
>= PTH in tref-20 .. +40 s, one per station) by grid search: homogeneous VP, VS = VP / 1.75, straight rays from the
node to the station at its elevation, L1 misfit with the origin time as the median residual. Grid: summit-centred,
+-12 km at 0.5 km, depth -4.0 (above sea level; summit -4.4) .. 14 km at 0.5 km.

Events: consistent PNSN matches within 10 km of the summit (strength_diag_feats.pkl C), 2010-2022, every prediction.
Reports our depth against the PNSN depth for eq, the depth distribution of PNSN su, and how well depth separates
PNSN eq below sea level from PNSN su, among the events the deployed model calls su.

    ~/miniconda3/envs/surface/bin/python src/retrain/summit_depth.py
Out: /data/wsd01/ak287/event_net/summit_depth.pkl (per event), summit_depth.txt
"""
import os, sys
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, RELABEL, MATCH, CL, Q, AMP, PICK, BIN   # noqa: E402
from pick_summit import STATIONS, SUMMIT, WIN_PRE                    # noqa: E402

VP, VPVS, PTH = 5.2, 1.75, 0.3
GX = np.arange(-12, 12.01, 0.5)
GZ = np.arange(-4.0, 14.01, 0.5)
KX = 111.2 * np.cos(np.radians(SUMMIT[0]))


def xyz(la, lo, el_m):
    return np.array([(lo - SUMMIT[1]) * KX, (la - SUMMIT[0]) * 111.2, -el_m / 1000.0])


GRID = np.stack(np.meshgrid(GX, GX, GZ, indexing="ij"), -1).reshape(-1, 3)


def locate(sta, tP, tS):
    """sta: (n,3) km; tP, tS: (n,) s or nan. Returns x, y, z, misfit, z range within misfit + 0.05 s, nP, nS."""
    kP, kS = np.isfinite(tP), np.isfinite(tS)
    if kP.sum() < 4:
        return dict(locP=int(kP.sum()), locS=int(kS.sum()))
    d = np.linalg.norm(GRID[:, None, :] - sta[None, :, :], axis=2)              # (nodes, n)
    obs = np.concatenate([tP[kP], tS[kS]])
    tt = np.concatenate([d[:, kP] / VP, d[:, kS] * VPVS / VP], axis=1)
    r = obs[None, :] - tt
    r -= np.median(r, axis=1, keepdims=True)
    mis = np.abs(r).mean(1)
    i = int(np.argmin(mis))
    ok = mis <= mis[i] + 0.05
    return dict(x=GRID[i, 0], y=GRID[i, 1], z=GRID[i, 2], misfit=float(mis[i]), z_lo=float(GRID[ok, 2].min()),
                z_hi=float(GRID[ok, 2].max()), locP=int(kP.sum()), locS=int(kS.sum()))


def day_depths(args):
    day, keep = args
    pk = pd.read_csv(os.path.join(RELABEL, day, "picks.csv"))
    pk = pk[pk.id.isin(keep) & pk.station.isin(STATIONS)]
    rows = []
    for i, g in pk.groupby("id"):
        sta = np.array([xyz(*STATIONS[s]) for s in g.station])
        win = lambda c: np.where((g[c] >= PTH) & g[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), g[c + "_t"], np.nan)
        rows.append(dict(id=i, **locate(sta, win("volpick_P"), win("volpick_S"))))
    return pd.DataFrame(rows)


def main():
    from sklearn.metrics import roc_auc_score
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t"]].drop_duplicates("evid").set_index("evid")
    t0 = pd.to_datetime(C.evid.map(P.t), utc=True, format="ISO8601")
    tr = pd.to_datetime(C.tref, utc=True, format="ISO8601")
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    dt = (tr - t0).dt.total_seconds()
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= 10) & C.etype.isin(["eq", "su"])].copy()
    C["day"] = tr[C.index].dt.strftime("%Y-%m-%d")
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    C["pred"] = np.array(CL)[clf.predict(C[Q + AMP + PICK])]
    D = pd.read_csv(os.path.join(HERE, "..", "..", "data", "label_rules", "pnsn_eq_100km.csv"))[["id", "depth"]]
    C["pnsn_depth"] = C.evid.map(D.set_index("id").depth)
    f = os.path.join(EN, "summit_depth.pkl")
    if not os.path.exists(f):
        with get_context("spawn").Pool(int(os.environ.get("PROCS", 12))) as p:
            pd.to_pickle(pd.concat(p.map(day_depths, [(d, set(g.id)) for d, g in C.groupby("day")], chunksize=4)), f)
    C = C.merge(pd.read_pickle(f), on="id", how="left")
    C["grp"] = np.select([C.etype == "su", C.pnsn_depth < -1.5, C.pnsn_depth < 0], ["PNSN su", "eq above -1.5 km", "eq -1.5..0"], "eq >= 0 km")
    L = [f"{len(C)} events; located (>= 4 P picks): {C.z.notna().mean():.2f}; VP {VP}, VP/VS {VPVS}",
         "our depth (km below sea level; summit -4.4) by group x deployed prediction (median, IQR, n):"]
    g = C[C.z.notna()].groupby(["grp", "pred"])
    L.append(pd.DataFrame({"z_med": g.z.median(), "z_q25": g.z.quantile(.25), "z_q75": g.z.quantile(.75),
                           "pnsn_med": g.pnsn_depth.median(), "misfit": g.misfit.median(), "locP": g.locP.median(),
                           "locS": g.locS.median(), "n": g.size()}).round(2).to_string())
    e = C[(C.etype == "eq") & C.z.notna()]
    L.append(f"\nPNSN eq: corr(our z, PNSN z) {np.corrcoef(e.z, e.pnsn_depth)[0, 1]:.2f}; median |dz| {np.median(np.abs(e.z - e.pnsn_depth)):.2f} km; "
             f"epicentre error median {np.median(np.hypot(e.x, e.y)):.1f} km from summit (PNSN dist median {e.dist.median():.1f})")
    S = C[(C.pred == "su") & C.z.notna() & ((C.etype == "su") | (C.pnsn_depth >= 0))]
    y = (S.etype == "eq").to_numpy()
    if y.sum() and (~y).sum():
        L.append(f"\nmodel-su events, PNSN eq >= 0 km ({y.sum()}) vs PNSN su ({(~y).sum()}): AUC of our depth {roc_auc_score(y, S.z):.3f}")
        for zc in (0, 1, 2, 3):
            L.append(f"  z >= {zc} km: eq kept {np.mean(S.z[y] >= zc):.2f}, su flagged {np.mean(S.z[~y] >= zc):.3f}")
        L.append("  by strength (stations >= 10 dB), z >= 1 km eq / su: " + ", ".join(
            f"{b} {np.mean(S.z[y & (BIN(S.n_snr10) == b).to_numpy()] >= 1):.2f}/{np.mean(S.z[~y & (BIN(S.n_snr10) == b).to_numpy()] >= 1):.3f}"
            for b in ["<=3", "4-7", ">=8"]))
    out = "\n".join(L)
    open(os.path.join(EN, "summit_depth.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
