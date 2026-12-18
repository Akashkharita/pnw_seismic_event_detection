"""Why is CC.PANH too quiet for su (and not for earthquakes)? Source step 1 follow-up (30 Nov 2026).

Residual of each su station reading under the eq-site-term path model (path_site.py fit2: model2.json, source_spectra
.parquet):  r = log10 A - gain - G_station - S_event + N log10 R + K R,  rows >= SNR_MIN dB.
For PANH, PARA and two comparison stations (OBSR, RER), median residual by
  flank      direction of the su from the summit (N / E / S / W, located su within 6 km of the summit)
  side       su on the station's side of the summit vs the far side (azimuth summit->su vs summit->station within 90 deg)
  distance   source-station distance
  sensor     PANH: Guralp CMG-6T/6TD to 2018-09-13, Nanometrics Trillium Compact Posthole + Centaur after (FDSN metadata)
  season     Dec-Apr (snow) vs Jul-Sep
  year
and the same station's earthquake residual (path_site.eq_rows, N = 1 fit) by sensor epoch, to separate a sensor/gain
effect (would show in eq too) from an su-only effect.
  ~/miniconda3/envs/surface/bin/python src/source/panh_check.py
Out: /data/wsd01/ak287/source/panh_check.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402

STA = ["CC.PANH", "CC.PARA", "CC.OBSR", "UW.RER"]
SENSOR_CHANGE = {"CC.PANH": "2018-09-13"}


def az(lat0, lon0, lat1, lon1):
    k = 111.32 * np.cos(np.radians(P.SUMMIT[0]))
    return np.degrees(np.arctan2((lon1 - lon0) * k, (lat1 - lat0) * 110.57)) % 360


def summarise(D, col):
    g = D.groupby(col, observed=True).r
    return {str(k): dict(med=round(float(v.median()), 3), n=int(v.size), ci=[round(float(x), 3) for x in np.percentile(
        [np.median(np.random.default_rng(1).choice(v.to_numpy(), v.size)) for _ in range(200)], [2.5, 97.5])]) for k, v in g if v.size >= 30}


def main():
    m = json.load(open(os.path.join(P.W, "model2.json")))
    S = pd.read_parquet(os.path.join(P.W, "source_spectra.parquet"))
    A = P.load()
    A = A[(A.label == "su") & (A.loc_basis == "catalog") & (A.snr_db >= P.SNR_MIN)].copy()
    A["S"] = [S.at[i, b] if i in S.index else np.nan for i, b in zip(A.id, A.band)]
    A = A.dropna(subset=["S"])
    A["G"] = [m["site"][b].get(s, np.nan) for s, b in zip(A.station, A.band)]
    A["N"], A["K"] = 0.5, A.band.map({b: v["K"] for b, v in m["model"].items()})
    A["r"] = A.la - A.G - A.S + A.N * np.log10(A.R) + A.K * A.R
    st = pd.read_csv(os.path.join(P.REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    sl = st.set_index("station")
    A["d_summit"] = np.hypot((A.lon - P.SUMMIT[1]) * 111.32 * np.cos(np.radians(P.SUMMIT[0])), (A.lat - P.SUMMIT[0]) * 110.57)
    A["az_src"] = az(P.SUMMIT[0], P.SUMMIT[1], A.lat, A.lon)
    A["flank"] = pd.cut((A.az_src + 45) % 360, [0, 90, 180, 270, 360], labels=["N", "E", "S", "W"])
    t = pd.to_datetime(A.t0, utc=True, format="ISO8601")
    A["year"], A["month"] = t.dt.year, t.dt.month
    A["season"] = np.where(A.month.isin([12, 1, 2, 3, 4]), "Dec-Apr", np.where(A.month.isin([7, 8, 9]), "Jul-Sep", "other"))
    A["rbin"] = pd.cut(A.R, [0, 4, 6, 8, 10, 13, 20])

    eq = P.eq_rows(); eq = eq[eq.snr_db >= P.SNR_MIN]; eq = eq[eq.groupby(["id", "band"]).station.transform("size") >= 4]
    out = {}
    for s in STA:
        sa = az(P.SUMMIT[0], P.SUMMIT[1], sl.at[s, "lat"], sl.at[s, "lon"])
        out[s] = dict(lat=float(sl.at[s, "lat"]), lon=float(sl.at[s, "lon"]), elev_m=float(sl.at[s, "elev_m"]), az_from_summit=round(float(sa), 1),
                      d_summit_km=float(sl.at[s, "d_summit_km"]), bands={})
        for b in ["1-2", "2-4", "4-8", "8-16"]:
            D = A[(A.station == s) & (A.band == b)].copy()
            near = D[D.d_summit <= 6]
            dd = (near.az_src - sa + 180) % 360 - 180
            near = near.assign(side=np.where(dd.abs() <= 90, "station side", "far side"))
            res = dict(all=round(float(D.r.median()), 3), n=len(D), flank=summarise(near, "flank"), side=summarise(near, "side"),
                       distance=summarise(D, "rbin"), season=summarise(D, "season"), year=summarise(D, "year"))
            if s in SENSOR_CHANGE:
                D["sensor"] = np.where(pd.to_datetime(D.t0, utc=True, format="ISO8601") < pd.Timestamp(SENSOR_CHANGE[s], tz="UTC"), "Guralp 6T (to 2018-09)", "Trillium Compact (2018-09 on)")
                res["sensor"] = summarise(D, "sensor")
                E = eq[eq.band == b]; fm = P.fit_band(E, n_spread=1.0)
                E = E.assign(r=E.la - E.station.map(fm["G"]) - E.id.map(fm["S"]) + np.log10(E.R) + fm["K"] * E.R)
                E = E[E.station == s]
                E = E.assign(sensor=np.where(pd.to_datetime(E.t0, utc=True, format="ISO8601") < pd.Timestamp(SENSOR_CHANGE[s], tz="UTC"), "Guralp 6T (to 2018-09)", "Trillium Compact (2018-09 on)"))
                res["eq_sensor"] = {k: dict(med=round(float(v.median()), 3), n=int(v.size)) for k, v in E.groupby("sensor").r}
            out[s]["bands"][b] = res
            print(s.split(".")[1], b, "all", res["all"], "n", res["n"], "| flank", {k: (v["med"], v["n"]) for k, v in res["flank"].items()},
                  "| side", {k: (v["med"], v["n"]) for k, v in res["side"].items()}, flush=True)
            print("     season", {k: v["med"] for k, v in res["season"].items()}, "| distance", {k: (v["med"], v["n"]) for k, v in res["distance"].items()}, flush=True)
            if "sensor" in res:
                print("     su by sensor", {k: (v["med"], v["n"]) for k, v in res["sensor"].items()}, "| eq by sensor", res["eq_sensor"], flush=True)
            print("     year", {k: v["med"] for k, v in res["year"].items()}, flush=True)
    json.dump(out, open(os.path.join(P.W, "panh_check.json"), "w"), indent=1)
    print("PANH_DONE")


if __name__ == "__main__":
    main()
