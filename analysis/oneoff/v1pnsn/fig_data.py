"""v1 vs PNSN: per-event match/label at the real time and at 4 shifted times; metrics with bootstrap CIs."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(0)
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")]
P = P[((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "su") & (P.dist <= 20)) | ((P.etype == "px") & (P.dist <= 100))].reset_index(drop=True)
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "most_common_class"])
m["t"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601").astype("int64") / 1e9
m = m.sort_values("t"); tc = m.t.to_numpy(); lab = m.most_common_class.map({"su": 0, "eq": 1, "px": 2}).to_numpy()
LO, HI, CEN = -110, 0, -45
SH = (-3600, -1800, 1800, 3600)
def labels(e):
    i0, i1 = np.searchsorted(tc, e + LO), np.searchsorted(tc, e + HI, side="right")
    out = np.full(len(e), -1)
    for k in np.nonzero(i1 > i0)[0]:
        out[k] = lab[i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - (e[k] + CEN))))]
    return out
O = labels(exp); CH = np.stack([labels(exp + s) for s in SH])          # (4, n)
P["cls_i"] = P.etype.map({"su": 0, "eq": 1, "px": 2})
CL = ["su", "eq", "px"]

def stats(idx):
    """found and chance-corrected label shares for events idx."""
    o, ch = O[idx], CH[:, idx]
    obs = (o >= 0).mean(); c = (ch >= 0).mean()
    found = (obs - c) / (1 - c)
    cnt = np.array([(o == k).sum() - (1 - found) * (ch == k).sum(1).mean() for k in range(3)]).clip(0)
    return obs, c, found, cnt / max(cnt.sum(), 1e-9)

def matrix(sel):
    """estimated truly-matched counts M[true, v1 label]"""
    M = np.zeros((3, 3))
    for t in range(3):
        idx = np.nonzero(sel & (P.cls_i.to_numpy() == t))[0]
        if len(idx) == 0: continue
        _, _, f, sh = stats(idx); M[t] = f * len(idx) * sh
    return M

def scores(M):
    rec = np.diag(M) / M.sum(1); pre = np.diag(M) / M.sum(0); f1 = 2 * pre * rec / (pre + rec)
    return dict(precision=pre.tolist(), recall=rec.tolist(), f1=f1.tolist(), macro_f1=float(np.nanmean(f1)), accuracy=float(np.trace(M) / M.sum()))

out = dict(window=[LO, HI], shifts=list(SH), n={c: int((P.etype == c).sum()) for c in CL})
allsel = np.ones(len(P), bool)
# per class: found, chance, observed, with bootstrap
cls_rows = []
for t, c in enumerate(CL):
    idx = np.nonzero(P.cls_i.to_numpy() == t)[0]
    obs, ch, f, sh = stats(idx)
    bs = [stats(rng.choice(idx, len(idx)))[2] for _ in range(300)]
    cls_rows.append(dict(cls=c, n=len(idx), observed=obs, chance=ch, found=f, found_ci=np.percentile(bs, [5, 95]).tolist(), labelled=sh.tolist()))
out["classes"] = cls_rows
M = matrix(allsel); out["matrix"] = M.tolist(); out["scores"] = scores(M)
bs = []
ids = np.arange(len(P))
for _ in range(200):
    b = rng.choice(ids, len(ids))
    # bootstrap by reindexing arrays
    Ob, CHb, cb = O[b], CH[:, b], P.cls_i.to_numpy()[b]
    Mb = np.zeros((3, 3))
    for t in range(3):
        o, ch = Ob[cb == t], CHb[:, cb == t]
        obs = (o >= 0).mean(); c = (ch >= 0).mean(); f = (obs - c) / (1 - c)
        cnt = np.array([(o == k).sum() - (1 - f) * (ch == k).sum(1).mean() for k in range(3)]).clip(0)
        Mb[t] = f * len(o) * cnt / cnt.sum()
    bs.append(scores(Mb))
out["scores_ci"] = {k: np.percentile([b[k] for b in bs], [5, 95]).tolist() for k in ["macro_f1", "accuracy"]}
out["scores_ci"].update({f"{k}_{c}": np.percentile([b[k][i] for b in bs], [5, 95]).tolist() for k in ["precision", "recall", "f1"] for i, c in enumerate(CL)})
# distance
bands = {"eq": [0, 10, 20, 40, 75], "su": [0, 2, 5, 10, 20], "px": [0, 40, 60, 80, 100]}
dist = []
for t, c in enumerate(CL):
    e = bands[c]
    for a, b in zip(e[:-1], e[1:]):
        idx = np.nonzero((P.cls_i.to_numpy() == t) & (P.dist > a) & (P.dist <= b))[0]
        if len(idx) < 30: continue
        obs, ch, f, sh = stats(idx)
        bsf = [stats(rng.choice(idx, len(idx)))[2] for _ in range(200)]
        dist.append(dict(cls=c, lo=a, hi=b, n=len(idx), found=f, ci=np.percentile(bsf, [5, 95]).tolist(), correct=sh[t]))
out["distance"] = dist
# magnitude (eq only), within 20 km and 20-75 km
mag = []
for a, b in [(-9, 0), (0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 9)]:
    for dlab, d0, d1 in [("0-20 km", 0, 20), ("20-75 km", 20, 75)]:
        idx = np.nonzero((P.etype == "eq").to_numpy() & (P.mag > a).to_numpy() & (P.mag <= b).to_numpy() & (P.dist > d0).to_numpy() & (P.dist <= d1).to_numpy())[0]
        if len(idx) < 30: continue
        obs, ch, f, sh = stats(idx)
        bsf = [stats(rng.choice(idx, len(idx)))[2] for _ in range(200)]
        mag.append(dict(band=dlab, lo=a, hi=b, n=len(idx), found=f, ci=np.percentile(bsf, [5, 95]).tolist()))
out["magnitude"] = mag
# dt histogram for the matching figure: all v1 starts within +-300 s of nearby eq and su arrivals
for key, sel in [("eq_near", (P.etype == "eq") & (P.dist <= 20)), ("su", P.etype == "su")]:
    e = exp[sel.to_numpy()]; i0, i1 = np.searchsorted(tc, e - 300), np.searchsorted(tc, e + 300)
    d = np.concatenate([tc[i0[k]:i1[k]] - e[k] for k in range(len(e))])
    h, b = np.histogram(d, bins=np.arange(-300, 301, 10))
    out[f"dt_{key}"] = dict(n=int(sel.sum()), edges=b.tolist(), per_event=(h / sel.sum()).tolist())
json.dump(out, open("fig_data.json", "w"), default=float)
print(json.dumps({k: out[k] for k in ["n", "scores", "scores_ci"]}, default=float, indent=0)[:1500])
for r in out["classes"]: print(r["cls"], round(r["observed"], 3), round(r["chance"], 3), round(r["found"], 3), [round(x, 3) for x in r["found_ci"]], [round(x, 3) for x in r["labelled"]])
for r in dist: print(r["cls"], r["lo"], r["hi"], r["n"], round(r["found"], 2), [round(x, 2) for x in r["ci"]], round(r["correct"], 2))
for r in mag: print(r["band"], r["lo"], r["hi"], r["n"], round(r["found"], 2))
