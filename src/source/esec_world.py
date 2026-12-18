"""Test the two-axis theory on ESEC mass movements away from Rainier, gated by waveform similarity to Rainier (8 Dec 2026).

Idea (user): events elsewhere whose waveforms look like Rainier mass movements share the mechanism / setting, so the theory
(falls: high onset P; snow avalanches: low P; both long rise) should hold on them too.
Events: ESEC v4 (subtype/esec_v4/Events.csv), start >= 2001, inside the station inventory box (feasibility.stations:
44.9-49.2 N, 123.0-120.5 W = Helens, Hood, Adams, Baker, Glacier Peak), more than 20 km from Rainier's summit (Rainier
events are already references). Classes from the ESEC type: 'avalanche' = any snow avalanche; 'fall' = rock fall, ice fall,
rock and ice fall (no 'avalanche' in the type); 'ice avalanche'; 'rock-ice avalanche' (rock/ice/debris avalanches);
others dropped. t0 = ESEC StartTime (UTC).
Same measurements as the Rainier references: fetch3c (nearest 3-comp stations within 15 km), pn_wide (P, first arrival,
peak, SNR per station), theory_label._env1 (nearest-station log envelope, first arrival -5 ... +115 s).
Similarity (class-blind gate): standardised log envelope correlation with every Rainier reference (SNR_old >= 25);
sim_mm = best correlation with a Rainier mass-movement reference (fall or avalanche), sim_q = best with a Rainier quake;
'similar' = sim_mm >= the median leave-one-out sim_mm of the Rainier mass-movement references themselves.
Tests (rule refit on Rainier refs with the same per-station rise and P, as wes_blind): P fall vs avalanche AUC (falls
higher) at SNR >= 25 and >= 35, all and similar-only; rise of each class vs Rainier quake refs; rule labels per class.
  ~/miniconda3/envs/surface/bin/python src/source/esec_world.py events|envelopes|analyse
Out: W/audit/esec_world/{events.csv, ids.txt, pn_wide_stations.parquet, envelopes.npz, events_feat.csv, result.json}
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/esec_world"
ESEC = "/data/wsd01/ak287/subtype/esec_v4/Events.csv"; RAINIER = (46.8528, -121.7604)
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}


def _cls(t):
    t = str(t).lower()
    if "snow" in t:
        return "avalanche"
    if ("rock fall" in t or "ice fall" in t or "rock and ice fall" in t) and "avalanche" not in t:
        return "fall"
    if t.strip() == "ice avalanche":
        return "ice avalanche"
    if "avalanche" in t and ("rock" in t or "ice" in t or "debris" in t):
        return "rock-ice avalanche"
    return None


def events():
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(ESEC, encoding="utf-8-sig"); d["cls"] = d.Type.map(_cls); d = d[d.cls.notna()].copy()
    d["Latitude"] = pd.to_numeric(d.Latitude, errors="coerce"); d["Longitude"] = pd.to_numeric(d.Longitude, errors="coerce")
    d["t0"] = pd.to_datetime(d.StartTime, errors="coerce").dt.tz_localize("UTC")
    d = d[(d.t0 >= "2001-01-01") & d.Latitude.between(44.9, 49.2) & d.Longitude.between(-123.0, -120.5)]
    dk = 111.2 * np.hypot(d.Latitude - RAINIER[0], (d.Longitude - RAINIER[1]) * np.cos(np.radians(RAINIER[0])))
    d = d[dk > 20]
    E = pd.DataFrame(dict(id="esecw" + d.Eid.astype(str), t0=d.t0.astype(str), lat=d.Latitude.values, lon=d.Longitude.values,
                          cls=d.cls.values, type=d.Type.values, name=d.Name.values, volume=d.Volume.values))
    E.to_csv(f"{O}/events.csv", index=False); open(f"{O}/ids.txt", "w").write("\n".join(E.id))
    print(len(E), "events", E.cls.value_counts().to_dict())


def envelopes():
    import theory_label as TL
    R = pd.read_csv(f"{W}/env_store/events.csv"); R = R[R.group.isin(REF)]
    ids = list(R.id) + open(f"{O}/ids.txt").read().split()
    with Pool(16) as p:
        out = p.map(TL._env1, ids, chunksize=4)
    ok = [(i, v, dd) for i, v, dd in out if v is not None]
    np.savez_compressed(f"{O}/envelopes.npz", ids=np.array([o[0] for o in ok]), env=np.stack([o[1] for o in ok]).astype(np.float32),
                        d_km=np.array([o[2] for o in ok])); print(len(ok), "envelopes")


def analyse():
    import wes_blind as WB
    E = pd.read_csv(f"{O}/events.csv")
    st = pd.read_parquet(f"{O}/pn_wide_stations.parquet"); X = WB._ev(st).merge(E, on="id")
    Rr = pd.read_csv(f"{W}/env_store/events.csv"); Rr = Rr[Rr.group.isin(REF)].assign(c=lambda x: x.group.map(REF))[["id", "c"]]
    R = WB._ev(pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet")).merge(Rr, on="id")
    # similarity gate
    Z = np.load(f"{O}/envelopes.npz", allow_pickle=True); ids = Z["ids"]; En = np.nan_to_num(Z["env"], nan=-4.0)
    En = (En - En.mean(1, keepdims=True)) / (En.std(1, keepdims=True) + 1e-9); pos = {k: i for i, k in enumerate(ids)}; dk = dict(zip(ids, Z["d_km"]))
    old = pd.read_csv(f"{W}/audit/su3d/pn_wide_events.csv")[["id", "snr_old"]]
    Rg = Rr.merge(old, on="id"); Rg = Rg[(Rg.snr_old >= 25) & Rg.id.isin(pos)]
    mm = Rg[Rg.c != "quake"].id.values; qq = Rg[Rg.c == "quake"].id.values
    Emm = En[[pos[i] for i in mm]]; Eq = En[[pos[i] for i in qq]]
    Cself = Emm @ Emm.T / En.shape[1]; np.fill_diagonal(Cself, -1); thr = float(np.median(Cself.max(1)))
    X["sim_mm"] = X.id.map(lambda i: float((En[pos[i]] @ Emm.T / En.shape[1]).max()) if i in pos else np.nan)
    X["sim_q"] = X.id.map(lambda i: float((En[pos[i]] @ Eq.T / En.shape[1]).max()) if i in pos else np.nan)
    X["d_near_km"] = X.id.map(dk); X["similar"] = X.sim_mm >= thr; X["closer_mm"] = X.sim_mm > X.sim_q
    X["heard"] = False
    res = dict(n_events=int(len(E)), n_with_features=int(len(X)), by_class=X.cls.value_counts().to_dict(),
               by_class_similar=X[X.similar].cls.value_counts().to_dict(), sim_threshold=round(thr, 3),
               n_refs_gate=dict(mm=int(len(mm)), quake=int(len(qq))),
               t_first_median_s=round(float(X.tf.median()), 1), d_near_km_median=round(float(X.d_near_km.median()), 1))
    med = lambda d: dict(n=int(len(d)), rise=round(float(d.rise.median()), 1), P=round(float(d.P.median()), 3), snr=round(float(d.snr.median()), 1),
                         sim_mm=round(float(d.sim_mm.median()), 3), closer_mm=round(float(d.closer_mm.mean()), 3)) if len(d) else None
    res["medians"] = {c: med(d) for c, d in X.groupby("cls")}
    res["medians_similar"] = {c: med(d) for c, d in X[X.similar].groupby("cls")}
    res["rainier_refs_medians"] = {c: dict(n=int(len(d)), rise=round(float(d.rise.median()), 1), P=round(float(d.P.median()), 3)) for c, d in R.groupby("c")}
    for nm, sub in (("all", X), ("similar", X[X.similar])):
        for g in (25.0, 35.0):
            s = sub[sub.snr >= g]
            res[f"P_fall_vs_aval_{nm}_snr{int(g)}"] = WB._auc(s[s.cls == "fall"].P, s[s.cls == "avalanche"].P)
            res[f"P_fall_vs_iceaval_{nm}_snr{int(g)}"] = WB._auc(s[s.cls == "fall"].P, s[s.cls == "ice avalanche"].P)
        for c in ("fall", "avalanche", "ice avalanche", "rock-ice avalanche"):
            res[f"rise_{c}_vs_rainier_quakes_{nm}"] = WB._auc(sub[sub.cls == c].rise, R[R.c == "quake"].rise)
    # rule labels (same refit as wes_blind; 'cls' column drives the tables)
    Xr = X.copy(); Xr["cls"] = Xr.cls
    out, Xl = WB._run(R, Xr.assign(t0=Xr.t0), "P", "rise", 35.0)
    res["rule_snrP35"] = {k: out[k] for k in ("step1_rise_s_at_p05", "step2_P_at_p05", "T3_rule_table", "T3_rule_table_Pok")}
    Xl.to_csv(f"{O}/events_feat.csv", index=False)
    res["events"] = Xl[["id", "name", "cls", "t0", "d_near_km", "n", "snr", "rise", "P", "sim_mm", "sim_q", "similar", "rule"]].round(3).to_dict(orient="records")
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1, default=str))


if __name__ == "__main__":
    {"events": events, "envelopes": envelopes, "analyse": analyse}[sys.argv[1]]()
