"""Data for the interactive clustering explorer (7 Dec 2026): a random sample of catalog su and all reference events,
on the 7 station-corrected physics features, plus audit summaries. Writes one compact JSON.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/export_cluster_explorer.py OUT.json
"""
import os, sys, json, ast
import numpy as np, pandas as pd
W = "/data/wsd01/ak287/source/epoch"
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
V = pd.read_parquet(f"{W}/physics_catalog/events.parquet").dropna(subset=FE)
S = V.sample(6000, random_state=0)
heard = np.where((S.year >= 2020) & (S.sens >= 0.5), S.fire.astype(float), np.nan)
su = dict(X=np.round(S[FE].values, 2).tolist(), M=np.round(S.M.values, 2).tolist(), snr=np.round(S.snr_db.values, 1).tolist(),
          year=S.year.astype(int).tolist(), month=S.month.astype(int).tolist(), heard=[None if np.isnan(h) else int(h) for h in heard],
          pQ=np.round(S.p_Q.values, 3).tolist(), cls=S.cls.tolist())
R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[~R.group.isin(["su", "noise"])].dropna(subset=FE)
E = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0", "source"]); U = pd.read_csv(f"{W}/ref_matched/refs.csv", usecols=["id", "uncertain"])
R = R.merge(E, on="id", how="left").merge(U, on="id", how="left")
t = pd.to_datetime(R.t0, utc=True, format="ISO8601")
refs = dict(X=np.round(R[FE].values, 2).tolist(), group=R.group.tolist(), id=R.id.tolist(), date=t.dt.strftime("%Y-%m-%d").tolist(),
            month=t.dt.month.astype(int).tolist(), source=R.source.fillna("").tolist(), uncertain=R.uncertain.fillna(False).astype(bool).tolist())
G = pd.read_csv(f"{W}/audit/continuum/grid.csv")
G["gap"] = G.gap.apply(ast.literal_eval)
grid = G.groupby(["scaling", "features", "null"]).apply(lambda d: dict(gap=np.round(np.mean(np.stack(d.gap.values), 0), 4).tolist(),
                                                                         k_first=d.k_first.tolist(), hdb=int(d.hdb100.max()), valley=round(d.valley3.mean(), 3),
                                                                         valley_null=round(d.valley3_null.mean(), 3))).reset_index()
grid = [dict(scaling=a, features=b, null=c, **v) for a, b, c, v in grid.itertuples(index=False, name=None)]
out = dict(features=FE, su=su, refs=refs, n_catalog=int(len(V)), grid=grid,
           regions=json.load(open(f"{W}/audit/continuum/regions.json")), season=json.load(open(f"{W}/audit/season/result.json")),
           ref_audit=json.load(open(f"{W}/audit/agent_class/ref_audit.json")))
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"), default=str)
print(len(S), len(R), os.path.getsize(sys.argv[1]) // 1024, "KB")
