"""Truth vs catalog seismic location vs automatic infrasound fix, on Rainier refs with array data (2020+)."""
import json, os, sys, shutil, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src/subtype"); import loud_infra as LI
S = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/ref3"
os.makedirs(f"{S}/wave", exist_ok=True); os.makedirs(f"{S}/infra", exist_ok=True)
D = json.loads(open("dashboard/ref_gallery/data.js").read()[len("window.REF="):-1]); E = pd.DataFrame(D["events"])
R = E[(E.region == "Rainier") & (pd.to_datetime(E.t_utc) >= "2020-07-14")].copy()
R = R[[os.path.exists(f"/data/wsd01/ak287/subtype/infra_scan/fstat/wave/{i}.npz") for i in R.id]]
C = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "label", "lat", "lon", "M", "n_sta"])
C["t"] = pd.to_datetime(C.onset_utc, utc=True); C = C[C.t >= "2020-07-01"].sort_values("t")
rows = []
for r in R.itertuples():
    t = pd.Timestamp(r.t_utc, tz="UTC"); c = C[(C.t > t - pd.Timedelta(seconds=90)) & (C.t < t + pd.Timedelta(seconds=90))]
    c = c.iloc[(c.t - t).abs().argsort()] if len(c) else c
    ev = json.load(open(f"dashboard/ref_gallery/ev/{r.id}.json"))["rec"]
    r0 = next((s for s in ev if s["tp"] is not None and np.isfinite(s["tp"])), None)
    s_t = r0["tp"] - r0["d"] / 3.0 if r0 else 0.0             # seismic peak at the source, s after the ref time
    os.path.exists(f"{S}/wave/{r.id}.npz") or os.symlink(f"/data/wsd01/ak287/subtype/infra_scan/fstat/wave/{r.id}.npz", f"{S}/wave/{r.id}.npz")
    rows.append(dict(id=r.id, group=r.group, t0=t, lat=r.lat, lon=r.lon, s_t=s_t,
                     c_lat=c.lat.iloc[0] if len(c) else np.nan, c_lon=c.lon.iloc[0] if len(c) else np.nan,
                     c_dt=(c.t.iloc[0] - t).total_seconds() if len(c) else np.nan, c_label=c.label.iloc[0] if len(c) else None))
R = pd.DataFrame(rows)
LI.O = S; LI._init_loc(); out = []
for r in R.to_dict("records"):
    row, alt = LI._loc_one(r); out.append(row)
L = pd.DataFrame(out).set_index("id"); R = R.set_index("id").join(L[["ok", "lat", "lon", "n_baz", "n_tp", "area_km2", "used"]].rename(columns={"lat": "i_lat", "lon": "i_lon"}))
km = LI.km
R["err_seis"] = km(R.c_lat, R.c_lon, R.lat, R.lon); R["err_infra"] = km(R.i_lat, R.i_lon, R.lat, R.lon); R["seis_infra"] = km(R.c_lat, R.c_lon, R.i_lat, R.i_lon)
R["err_summit"] = km(R.lat, R.lon, *LI.SUM)
pd.set_option("display.width", 220)
print(R[["group", "c_dt", "c_label", "err_seis", "ok", "n_baz", "n_tp", "area_km2", "err_infra", "seis_infra", "err_summit", "used"]].round(2).to_string())
for g, d in [("all", R)] + list(R.groupby("group")):
    both = d[d.err_seis.notna() & d.err_infra.notna()]
    print(f"{g}: n {len(d)} | seismic located {d.err_seis.notna().sum()} median err {d.err_seis.median():.2f} km | infra fix {d.err_infra.notna().sum()} median err {d.err_infra.median():.2f} | "
          f"both {len(both)}: seis {both.err_seis.median():.2f} infra {both.err_infra.median():.2f} seis-infra {both.seis_infra.median():.2f} | summit guess {d.err_summit.median():.2f}")
R.to_csv(f"{S}/ref_3way.csv")
