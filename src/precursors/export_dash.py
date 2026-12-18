"""Flat tables for the precursors dashboard (Rainier Precursors, a Data artifact) from data/precursors/stack.json.

  ~/miniconda3/envs/surface/bin/python src/precursors/export_dash.py
Out: data/precursors/dash/summary.csv, curves.csv, timelines.csv, events.csv, significant.csv, mags.csv, size.csv,
     helens.csv (Mount St Helens replication, src/helens: data/helens/stack.json + storm.json),
     storm.csv (storm or slope? precursor_storm.py, precursor_where.py and the St Helens storm step)
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "..", "..", "data", "precursors", "stack.json")
OUT = os.path.join(HERE, "..", "..", "data", "precursors", "dash")
NAMES = {"all targets": "All big events", "rock fall": "Rockfalls", "ice fall": "Ice falls", "avalanche": "Avalanches",
         "debris flow": "Debris flows", "unknown": "Flow log, unlabelled", "large su": "Our largest surface events"}


def main():
    os.makedirs(OUT, exist_ok=True)
    J = json.load(open(IN))
    rows = []
    for area, a in J["stats"].items():
        for sub, s in a.items():
            for grp, g in s.items():
                for w in J["windows"]:
                    v = g[w]
                    rows.append(dict(key=f"{area}|{sub}|{NAMES.get(grp, grp)}|{w}", area=area, subset=sub, group=NAMES.get(grp, grp), window=w,
                                     n_events=g["n_targets"], observed=v["n"], expected=v["expected"], ratio=v["ratio"],
                                     random_median=v["null_median"], random_05=v["null_05"], random_95=v["null_95"],
                                     percentile=v["pct"], above_random_95=bool(v["ratio"] > v["null_95"])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False)

    rows = []
    for key, s in J["series"].items():
        area, scale = key.split("|")
        e = np.array(s["edges"])
        unit = 24 if scale == "hours" else 1
        mids = ((e[:-1] + e[1:]) / 2 * unit).round(2)
        for x, y in zip(mids, s["null"]):
            rows.append(dict(area=area, scale=scale, group="Random times", subset="all", n_events=s["n_null"], t_mid=x, rate_ratio=y))
        for gk, g in s["groups"].items():
            grp, sub = gk.split("|")
            for x, y in zip(mids, g["curve"]):
                rows.append(dict(area=area, scale=scale, group=NAMES.get(grp, grp), subset=sub, n_events=g["n"], t_mid=x, rate_ratio=y))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "curves.csv"), index=False)

    e = np.array(J["timeline_edges"]) * 24
    rows = []
    for t in J["timelines"]:
        for a, b, c in zip(e[:-1], e[1:], t["counts"]):
            rows.append(dict(event=t["i"], hours_from=round(a, 1), hours_to=round(b, 1), count=c, background_per_2h=t["bg_per_2h"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "timelines.csv"), index=False)

    T = pd.DataFrame(J["targets"]).reset_index().rename(columns={"index": "event"})
    T["kind"] = T.kind.map(lambda k: NAMES.get(k, k))
    T["has_timeline"] = T.event.isin([t["i"] for t in J["timelines"]])
    T["note"] = T.note.fillna("").str.slice(0, 140)
    T["S"], T["r_km"] = T.S.round(2), T.r_km.round(1)
    T[["event", "src", "kind", "t", "S", "lat", "lon", "r_km", "isolated", "has_timeline", "note"]].round(4).to_csv(os.path.join(OUT, "events.csv"), index=False)

    rows = []
    for area, f in J["frac"].items():
        for grp, v in f.items():
            g = "Random times" if grp == "random times" else NAMES.get(grp, grp)
            rows.append(dict(key=f"{area}|{g}", area=area, group=g, h1=round(100 * v["1 h"]), h6=round(100 * v["6 h"]), h24=round(100 * v["24 h"]), d7=round(100 * v["7 d"])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "significant.csv"), index=False)
    # magnitude-based tests (precursor_mags.py)
    G = json.load(open(os.path.join(os.path.dirname(IN), "mags.json")))
    rows = []
    for sub in ("all", "isolated"):
        for grp, r in G.get(sub, {}).items():
            g = NAMES.get(grp, grp)
            rows.append(dict(key=f"{sub}|{g}", subset=sub, group=g, n_events=r["n"],
                             h1=r["1 h"]["count"], h1_random95=r["1 h"]["count_95"], h24=r["24 h"]["count"], h24_random95=r["24 h"]["count_95"],
                             d7=r["7 d"]["count"], d7_random95=r["7 d"]["count_95"], dmeanM_24h=r["24 h"]["dmeanM"],
                             b_before=r["b"]["before"], b_month=r["b"]["month"], b_change=r["b"]["change"],
                             b_change_random05=r["b"]["null_05"], b_change_random95=r["b"]["null_95"]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "mags.csv"), index=False)
    SUBN = {"all": "All", "isolated": "Isolated", "alone": "Alone (nothing near its size within 3 km in the week before)"}
    rows = []
    for sub, v in G["size"].items():
        for half in ("lower", "upper"):
            r = v[half]
            rows.append(dict(key=f"{sub}|{half}", set=SUBN[sub], half=f"{'below' if half == 'lower' else 'at or above'} M {v['median_M']}", n_events=r["n"],
                             h1=r["ratio"]["1 h"], h1_random95=r["random_95"]["1 h"], h24=r["ratio"]["24 h"], h24_random95=r["random_95"]["24 h"],
                             d7=r["ratio"]["7 d"], d7_random95=r["random_95"]["7 d"],
                             p_bigger_1h=v["p"]["1 h"] if half == "upper" else None, p_bigger_24h=v["p"]["24 h"] if half == "upper" else None,
                             p_bigger_7d=v["p"]["7 d"] if half == "upper" else None))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "size.csv"), index=False)

    # Mount St Helens: isolated big events, su at >= 2 crater stations with SNR >= 6
    H = os.path.join(HERE, "..", "..", "data", "helens")
    S, M = json.load(open(os.path.join(H, "stack.json")))["6"], json.load(open(os.path.join(H, "storm.json")))
    rows = []
    for k, name in [("largest PNSN su", "Largest PNSN surface events"), ("avalanche", "Snow avalanches"), ("debris flow / lahar", "Debris flows")]:
        g, m = S[f"isolated|{k}"], M[k]
        r = dict(key=k, group=name, n_events=g["n"])
        for w, c in [("1 h", "h1"), ("6 h", "h6"), ("24 h", "h24"), ("7 d", "d7")]:
            r[c], r[c + "_random95"] = g[w]["ratio"], g[w]["random_95"]
        r.update(other_h1=m["other 1 h"]["ratio"], other_h6=m["other 6 h"]["ratio"], weak_before=round(100 * m["weak_before"]), weak_background=round(100 * m["weak_background"]))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "helens.csv"), index=False)

    # storm or slope: isolated rock & ice failures at Rainier, isolated largest PNSN su at St Helens
    P = os.path.join(HERE, "..", "..", "data", "precursors")
    St, Wh = json.load(open(os.path.join(P, "storm.json")))["rock & ice"], json.load(open(os.path.join(P, "where.json")))
    Hs = M["largest PNSN su"]
    rows = []

    def add(key, test, get):
        r = dict(key=key, test=test)
        for w, c in [("1 h", "h1"), ("6 h", "h6"), ("24 h", "h24")]:
            v = get(w)
            r[c], r[c + "_random95"] = (v["ratio"], v["random_95"]) if v else (None, None)
        rows.append(r)
    add("r_near", "Rainier: surface events within 3 km of the failure", lambda w: Wh["su 0-3 km"][w])
    add("r_mid", "Rainier: surface events 3-6 km away", lambda w: Wh["su 3-6 km"][w])
    add("r_far", "Rainier: surface events 6-15 km away", lambda w: Wh["su 6-15 km"][w])
    add("r_local", "Rainier: within 3 km ÷ 6-15 km (local excess)", lambda w: Wh["near_over_far"][w])
    add("r_hours", "Rainier: within 3 km, against the same clock hours", lambda w: St.get(f"su same hours {w}"))
    add("r_dry", "Rainier: within 3 km, dry days only", lambda w: St["dry"][w])
    add("r_other_near", "Rainier: other events at stations < 4 km away", lambda w: Wh["other 0-4 km"][w])
    add("r_other_far", "Rainier: other events at stations > 8 km away", lambda w: Wh["other 8-99 km"][w])
    add("r_noise", "Rainier: noise detections", lambda w: Wh["other: noise"][w])
    add("r_excess", "Rainier: within 3 km ÷ all other events", lambda w: St[f"excess {w}"])
    Wx = json.load(open(os.path.join(P, "weather.json")))["matched"]
    mt = lambda k: (lambda w: dict(ratio=Wx[k][w]["ratio"], random_95=Wx[k][w]["matched_95"]))
    add("w_near", "Rainier: within 3 km, against weather-matched random times", mt("su 0-3 km"))
    add("w_other_far", "Rainier: other events > 8 km away, against weather-matched random times", mt("other 8-99 km"))
    add("w_noise", "Rainier: noise detections, against weather-matched random times", mt("other: noise"))
    add("h_su", "St Helens: surface events at the crater", lambda w: Hs[f"su {w}"])
    add("h_other", "St Helens: other events at the crater", lambda w: Hs[f"other {w}"])
    add("h_excess", "St Helens: surface ÷ other events", lambda w: Hs[f"su / other {w}"])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "storm.csv"), index=False)
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    main()
