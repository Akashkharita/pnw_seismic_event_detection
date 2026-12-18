# associate_catalog.py
#
# Network association of the GPU detections (daily_detection_gpu.py) into a labelled event catalog,
# with the rule chosen in data/label_rules (Phase 3 + merge_energy.py):
#   1. Peak key, W60: anchor on the earliest unassigned detection PEAK, take every detection peaking in
#      [anchor-20, anchor+60+20] s (gen_com_events_v3 logic, keyed on peak instead of start).
#   2. Merge + energy check (k=1, D=90): walking the groups in time order, group g goes into the next group h when
#      they share >=1 station (after one vote per station), h's median peak is <=90 s after g's, and g is "quiet":
#      fewer than 3 of g's stations reach 3x their own noise (median 1 s RMS in [g.lo-200, g.lo-20]) between
#      g.lo-20 and h's arrival at that station (first 3x bin in [h.lo-30, h.hi+30]; none -> g.hi+30).
#      A group that absorbed a predecessor is not merged forward (no chaining). Needs envelope_pass.py output;
#      stations without an envelope are left out of the check. --no_merge skips step 2.
#   3. One vote per station (highest max_prob), keep groups with >=3 stations.
#   4. Label = argmax over classes of sum(max_prob x w), w = clip(log10(snr), 0, 1), snr NaN -> 3.
#      score = (top weighted sum - runner-up) / sqrt(n_sta)   (higher = more confident).
# Test results of this rule on 3,205 PNSN events (2018-22): macro-F1 0.899 vs 0.862 for the production rule.
#
# Outputs in --out: events.csv (one row per event), members.csv.gz (the voting detection of each station),
# dets_<year>.pkl (cached detections), merges.csv (which groups were merged).
#
# Usage (amploc env):
#   python associate_catalog.py --det ../data/detection_gpu --env ../data/envelopes --out ../data/catalog_v2

import os
import glob
import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

CL = ["eq", "px", "su"]
GAP, W = 20, 60
K_OVERLAP, D_MERGE = 1, 90
LOUD, N_LOUD = 3.0, 3


# ── detections ─────────────────────────────────────────────────────────────────
def _read(f):
    d = pd.read_csv(f, usecols=["station", "network", "class", "max_prob", "start_time", "peak_time", "snr"])
    if not len(d):
        return None
    return pd.DataFrame(dict(sta=d.network + "." + d.station, cls=d["class"],
                             ts=pd.to_datetime(d.start_time, utc=True).astype("int64") / 1e9,
                             tp=pd.to_datetime(d.peak_time, utc=True).astype("int64") / 1e9,
                             mx=d.max_prob, snr=d.snr))


def load_detections(det_dir, out_dir, workers):
    parts = []
    for ydir in sorted(glob.glob(os.path.join(det_dir, "[12][0-9][0-9][0-9]"))):
        y = os.path.basename(ydir); cache = os.path.join(out_dir, f"dets_{y}.pkl")
        if not os.path.exists(cache):
            with mp.Pool(workers) as p:
                d = [x for x in p.map(_read, sorted(glob.glob(os.path.join(ydir, "*_events.csv"))), chunksize=64)
                     if x is not None]
            pd.concat(d, ignore_index=True).to_pickle(cache)
        parts.append(pd.read_pickle(cache)); print(y, len(parts[-1]), "detections", flush=True)
    return pd.concat(parts, ignore_index=True)


# ── association ────────────────────────────────────────────────────────────────
def assoc(d):
    """Anchor clustering on peak time (phase2_assoc_blind.assoc with key='tp', W=60)."""
    d = d.sort_values("tp", kind="stable").reset_index(drop=True); k = d.tp.values
    lab = np.full(len(d), -1); cid = 0; i = 0
    while i < len(d):
        j0, j1 = np.searchsorted(k, k[i] - GAP), np.searchsorted(k, k[i] + W + GAP, side="right")
        lab[j0:j1] = np.where(lab[j0:j1] == -1, cid, lab[j0:j1]); cid += 1; i = j1
    d["cid"] = lab
    return d


def one_vote(a):
    return a.sort_values("mx", ascending=False, kind="stable").drop_duplicates(["cid", "sta"])


# ── envelopes (envelope_pass.py) ───────────────────────────────────────────────
class Envelopes:
    def __init__(self, root):
        self.root, self.cache = root, {}

    def _day(self, sta, day):
        key = (sta, day)
        if key not in self.cache:
            f = os.path.join(self.root, day[:4], f"{sta}_{day}.npz")
            if os.path.exists(f):
                z = np.load(f); self.cache[key] = (float(z["e0"]), np.sqrt(10 ** z["lms"].astype(np.float64)))
            else:
                self.cache[key] = None
            if len(self.cache) > 4000:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def get(self, sta, a, b):
        """(t, rms) of the 1 s bins of `sta` starting in [a, b] (POSIX s), stitched over day files; None if none."""
        ts, rs = [], []
        for day in sorted({pd.Timestamp(x, unit="s").strftime("%Y%m%d") for x in (a, b)}):
            e = self._day(sta, day)
            if e is None:
                continue
            e0, r = e; i, j = max(int(np.floor(a - e0)), 0), min(int(np.ceil(b - e0)) + 1, len(r))
            if j > i:
                ts.append(e0 + np.arange(i, j)); rs.append(r[i:j])
        if not ts:
            return None
        return np.concatenate(ts), np.concatenate(rs)


def quiet(env, g, h):
    """merge_energy.quiet on continuous envelopes: True if fewer than 3 of g's stations are loud before h arrives."""
    (gsta, gtp), (_, htp) = g, h
    glo, ghi, hlo, hhi = gtp.min(), gtp.max(), htp.min(), htp.max()
    n = 0
    for st in np.unique(gsta):
        x = env.get(st, glo - 200, max(hhi + 30, ghi + 30))
        if x is None:
            continue
        t, r = x
        nw = (t >= glo - 200) & (t < glo - 20)
        nz = np.nanmedian(r[nw]) if nw.any() else np.nan
        if not nz > 0:
            continue
        q = r / nz
        on = np.where((t >= hlo - 30) & (t <= hhi + 30) & (q >= LOUD))[0]
        end = t[on[0]] if len(on) else ghi + 30
        w = (t >= glo - 20) & (t < end)
        if w.any() and np.nanmax(q[w]) >= LOUD:
            n += 1
    return n < N_LOUD


_ENV = None


def _quiet_chunk(args):
    global _ENV
    root, pairs = args
    if _ENV is None:
        _ENV = Envelopes(root)
    return [quiet(_ENV, g, h) for g, h in pairs]


def merge(a, env_root, workers):
    """Apply the merge + energy rule; returns relabelled detections and a table of the merges."""
    v = one_vote(a)
    med = v.groupby("cid").tp.median()
    cids = med.index.values
    # candidate pairs: consecutive groups, >= K_OVERLAP shared stations, <= D_MERGE s apart
    nxt = pd.Series(cids[1:], index=cids[:-1])
    s = v[["cid", "sta"]].copy(); s["c1"] = s.cid.map(nxt)
    ov = s.merge(v[["cid", "sta"]].rename(columns={"cid": "c1"}), on=["c1", "sta"]).groupby("cid").size()
    c0 = ov[ov >= K_OVERLAP].index.values
    c1 = nxt.loc[c0].values
    keep = (med.loc[c1].values - med.loc[c0].values) <= D_MERGE
    c0, c1 = c0[keep], c1[keep]
    print(f"{len(c0)} candidate pairs for the energy check", flush=True)
    u = v[v.cid.isin(np.union1d(c0, c1))].sort_values("cid", kind="stable")
    cu, i0 = np.unique(u.cid.values, return_index=True)
    vg = dict(zip(cu, zip(np.split(u.sta.values, i0[1:]), np.split(u.tp.values, i0[1:]))))
    pairs = [(vg[x], vg[y]) for x, y in zip(c0, c1)]
    step = 2000
    chunks = [(env_root, pairs[i:i + step]) for i in range(0, len(pairs), step)]
    with mp.Pool(workers) as p:
        q = np.concatenate([np.array(r, bool) for r in p.imap(_quiet_chunk, chunks)]) if chunks else np.array([], bool)
    absorbed, rows, to = set(), [], {}
    for x, y, qq in zip(c0, c1, q):
        if x in absorbed or not qq:
            continue
        to[x] = y; absorbed.add(y)
        rows.append(dict(cid_from=x, cid_to=y, n_from=len(vg[x][0]), dt=med.loc[y] - med.loc[x]))
    a = a.copy(); a["cid"] = a.cid.map(to).fillna(a.cid).astype(a.cid.dtype) if to else a.cid   # map, not replace: replace with a big dict is ~O(rows x keys), hours on 16 years (no chains, so the same result)
    return a, pd.DataFrame(rows), int(q.sum()), len(q)


# ── events ─────────────────────────────────────────────────────────────────────
def events(a):
    v = one_vote(a)
    n = v.groupby("cid").sta.nunique(); v = v[v.cid.map(n) >= 3].copy()
    v["w"] = np.clip(np.log10(np.maximum(v.snr.fillna(3).values, 1)), 0, 1)
    v["ws"] = v.mx * v.w
    S = v.pivot_table(index="cid", columns="cls", values="ws", aggfunc="sum", fill_value=0).reindex(columns=CL, fill_value=0)
    g = v.groupby("cid")
    E = pd.DataFrame(dict(t=g.tp.median(), t_first=g.tp.min(), t_last=g.tp.max(), n_sta=g.size()))
    E = E.join(S.add_prefix("s_"))
    sv = np.sort(S.values, 1)
    E["label"] = np.array(CL)[S.values.argmax(1)]
    E["score"] = (sv[:, -1] - sv[:, -2]) / np.sqrt(E.n_sta.values)
    E["stations"] = g.sta.apply(lambda s: ",".join(sorted(s)))
    E = E.sort_values("t").reset_index()
    E.insert(0, "event_id", np.arange(len(E)))
    v["event_id"] = v.cid.map(E.set_index("cid").event_id)
    for c in ("t", "t_first", "t_last"):
        E[c] = pd.to_datetime(E[c], unit="s", utc=True)
    return E, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="../data/detection_gpu")
    ap.add_argument("--env", default="../data/envelopes")
    ap.add_argument("--out", default="../data/catalog_v2")
    ap.add_argument("--no_merge", action="store_true")
    ap.add_argument("--det_cache", default=None, help="folder with dets_<year>.pkl (default: --out)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--start", default=None, help="YYYY-MM-DD, optional (testing)")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD, optional (testing)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = load_detections(args.det, args.det_cache or args.out, args.workers)
    if args.start:
        d = d[d.tp >= pd.Timestamp(args.start, tz="UTC").timestamp()]
    if args.end:
        d = d[d.tp < pd.Timestamp(args.end, tz="UTC").timestamp()]
    print(f"{len(d)} detections", flush=True)
    a = assoc(d)
    print(f"{a.cid.nunique()} groups", flush=True)
    if not args.no_merge:
        a, M, nq, nc = merge(a, args.env, args.workers)
        print(f"quiet {nq}/{nc} candidates, {len(M)} merges", flush=True)
        M.to_csv(os.path.join(args.out, "merges.csv"), index=False)
    E, v = events(a)
    if not args.no_merge:
        E["merged"] = E.cid.isin(M.cid_to) if len(M) else False
    E.drop(columns="cid").to_csv(os.path.join(args.out, "events.csv"), index=False)
    v[["event_id", "sta", "cls", "ts", "tp", "mx", "snr", "w"]].to_csv(os.path.join(args.out, "members.csv.gz"), index=False)
    print(E.label.value_counts().to_string(), flush=True)
    print(f"{len(E)} events -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
