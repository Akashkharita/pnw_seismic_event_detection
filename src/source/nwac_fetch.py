"""NWAC avalanche observations (avalanche.org obs API, public) near Mount Rainier (8 Dec 2026).

Pulls every avalanche observation in a box around Rainier per season (the public list endpoint answers with an Origin: nwac.us
header; filters are date[gte], date[lte], bbox = minlon,minlat,maxlon,maxlat, as in the NWAC widget), keeps those within R_KM of the summit, and writes them with date, time, time_known, size, type and trigger.
  ~/miniconda3/envs/surface/bin/python src/source/nwac_fetch.py
Out: W/audit/nwac/{all_raw.parquet, rainier.csv}
"""
import json, time
import numpy as np, pandas as pd, requests
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/nwac"
URL = "https://api.avalanche.org/obs/v1/public/avalanche_observation/list/"
H = {"Origin": "https://nwac.us", "Referer": "https://nwac.us/observations/"}
SUMMIT = (46.8529, -121.7604); R_KM = 15.0; BBOX = "-122.05,46.70,-121.45,47.00"


def pull(a, b):
    rows, page = [], 1
    while True:
        r = requests.get(URL, params={"date[gte]": a, "date[lte]": b, "bbox": BBOX, "page": page, "page_size": 100, "sort_by": "date", "sort_order": "asc"}, headers=H, timeout=60)
        r.raise_for_status(); j = r.json(); rows += j["results"]
        if page >= j["pages"]:
            return rows
        page += 1; time.sleep(0.3)


def main():
    rows = []
    for y in range(2009, 2027):
        got = pull(f"{y}-07-01", f"{y + 1}-06-30"); rows += got; print(y, len(got), flush=True)
    D = pd.DataFrame(rows).drop_duplicates("id")
    D["lat"] = D.location_point.map(lambda p: p.get("lat") if isinstance(p, dict) else np.nan)
    D["lon"] = D.location_point.map(lambda p: p.get("lng") if isinstance(p, dict) else np.nan)
    D["d_km"] = 111.2 * np.hypot(D.lat - SUMMIT[0], (D.lon - SUMMIT[1]) * np.cos(np.radians(SUMMIT[0])))
    D.astype(str).to_parquet(f"{O}/all_raw.parquet", index=False)
    keep = ["id", "observation_id", "obs_date", "date", "date_known", "time", "time_known", "lat", "lon", "d_km", "location_name", "number",
            "aspect", "elevation", "avalanche_type", "trigger", "cause", "d_size", "r_size", "width", "vertical_fall", "comments", "observer_type", "obs_source"]
    R = D[D.d_km <= R_KM][[c for c in keep if c in D.columns]].sort_values("date")
    R.to_csv(f"{O}/rainier.csv", index=False); print(len(D), "avalanche obs in the box;", len(R), "within", R_KM, "km of the summit", flush=True)


if __name__ == "__main__":
    main()
