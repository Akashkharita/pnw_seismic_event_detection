"""Robustness of the PhaseNet P-probability difference between falls and avalanches (7 Dec 2026).
impulse_features.py found falls p_max 0.60 vs avalanches 0.15 (AUC 0.21, season-stratified p 0.0025; 19 features tested).
Re-run P/S on the same stations with other PhaseNet weights, and report by label source and by nearest station only.
  ~/miniconda3/envs/surface/bin/python src/source/pmax_check.py
Out: W/audit/impulse/pmax_check.json
"""
import os, json, warnings
import numpy as np, pandas as pd
import impulse_features as F
warnings.filterwarnings("ignore")
WEIGHTS = ["instance", "original", "scedc", "stead", "ethz"]


def run(r, S, w):
    import seisbench.models as sbm, torch
    F._PN = sbm.PhaseNet.from_pretrained(w); F._PN.eval(); torch.set_num_threads(2)
    z = np.load(os.path.join(F.WM, f"{r['id']}.npz"), allow_pickle=True); off = (pd.Timestamp(r["t0"]) - pd.Timestamp(str(z["start"]))).total_seconds()
    out = []
    for s in S.itertuples():
        i = list(z["stations"]).index(s.sta) if s.sta in list(z["stations"]) else None
        if i is None:
            continue
        v = F._phasenet(np.asarray(z["data"][i], float), float(z["fs"][i]), s.t_on_hi, off); out.append(dict(id=r["id"], sta=s.sta, d_km=s.d_km, w=w, **v))
    return out


def main():
    St = pd.read_parquet(f"{F.O}/stations.parquet"); E = pd.read_csv(f"{F.W}/env_store/events.csv")
    keep = E[E.group.isin(["rockfall", "ice fall", "snow avalanche"])]
    q = E[E.group.isin(["icequake", "summit LF"])].sample(60, random_state=0); keep = pd.concat([keep, q])
    avail = [w for w in WEIGHTS if os.path.exists(os.path.expanduser(f"~/.seisbench/models/v3/phasenet/{w}.pt.v2")) or os.path.exists(os.path.expanduser(f"~/.seisbench/models/v3/phasenet/{w}.pt.v1"))]
    rows = []
    for w in avail:
        for r in keep.to_dict("records"):
            rows += run(r, St[St.id == r["id"]], w)
        print("done", w, flush=True)
    D = pd.DataFrame(rows).merge(E[["id", "group", "source", "t0"]], on="id")
    D["c"] = D.group.replace({"rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche", "icequake": "quake", "summit LF": "quake"})
    D["winter"] = pd.to_datetime(D.t0, utc=True, format="ISO8601").dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    from sklearn.metrics import roc_auc_score
    res = {}
    for w, d in D.groupby("w"):
        ev = d.groupby(["id", "c", "source", "winter"]).p_max.median().reset_index(); near = d.sort_values("d_km").groupby("id").first().reset_index()
        fa = ev[ev.c.isin(["fall", "avalanche"])]; y = (fa.c == "avalanche").astype(int)
        r = dict(median=ev.groupby("c").p_max.median().round(3).to_dict(), auc_fall_aval=round(float(roc_auc_score(y, fa.p_max)), 3),
                 nearest_only=round(float(roc_auc_score((near[near.c.isin(["fall", "avalanche"])].c == "avalanche").astype(int), near[near.c.isin(["fall", "avalanche"])].p_max)), 3),
                 by_source={s: dict(fall=round(float(g[g.c == "fall"].p_max.median()), 3) if (g.c == "fall").any() else None,
                                    aval=round(float(g[g.c == "avalanche"].p_max.median()), 3) if (g.c == "avalanche").any() else None, n=int(len(g))) for s, g in fa.groupby("source")},
                 winter_only=dict(fall=round(float(fa[(fa.winter == 1) & (fa.c == "fall")].p_max.median()), 3), aval=round(float(fa[(fa.winter == 1) & (fa.c == "avalanche")].p_max.median()), 3),
                                  n_fall=int(((fa.winter == 1) & (fa.c == "fall")).sum())))
        res[w] = r; print(w, json.dumps(r), flush=True)
    json.dump(res, open(f"{F.O}/pmax_check.json", "w"), indent=1); print("PMAX_DONE", flush=True)


if __name__ == "__main__":
    main()
