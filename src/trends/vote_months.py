"""When does v13 start calling su less often, station by station? For every station within 22 km (the final-label
stations), the same waveform judged by two models: the station's voting detection in a catalog event
(catalog_v2 members.csv.gz) where the raw v3 detector says su with snr >= SNR, and the v13 row of that event and
station (relabel qxn.csv). Per station and month (usable station-days only, data/trends/station_days.csv): the
share v13 also calls su (and px, eq). Then per station the best single step in that share (2018-25, months with >=
MIN_N) and its size. If every station steps in the same month, something common changed then; if not, it is gradual.

  ~/miniconda3/envs/surface/bin/python src/trends/vote_months.py
Out: /data/wsd01/ak287/trends/vote_months.parquet (rows), data/trends/vote_months.txt / .json, vote_months.csv
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR

RELABEL = "/data/wsd01/ak287/relabel/days"
CACHE = "/data/wsd01/ak287/trends/vote_months.parquet"
SNR, MIN_N = 5.0, 30
M_DAY = None


def init(m):
    global M_DAY
    M_DAY = m


def one(day):
    f = os.path.join(RELABEL, day, "qxn.csv")
    if day not in M_DAY or not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "p_eq", "p_px", "p_su", "snr_db"])
    q = q[q.model == "v13"].drop(columns="model")
    return M_DAY[day].merge(q, on=["id", "station"])


def main():
    if not os.path.exists(CACHE):
        sta = set(pd.read_csv(os.path.join(RELABEL, "2023-06-15", "qxn.csv"), usecols=["station"]).station) | \
              set(pd.read_csv(os.path.join(RELABEL, "2019-06-15", "qxn.csv"), usecols=["station"]).station)
        parts = []
        for c in pd.read_csv(os.path.join(TR, "..", "catalog_v2", "members.csv.gz"), usecols=["event_id", "sta", "cls", "tp", "snr"], chunksize=2_000_000):
            parts.append(c[(c.cls == "su") & (c.snr >= SNR) & c.sta.isin(sta)])
        M = pd.concat(parts, ignore_index=True)
        M["id"] = "v2_" + M.event_id.astype(str)
        M["day"] = pd.to_datetime(M.tp, unit="s").dt.strftime("%Y-%m-%d")
        M = M.rename(columns={"sta": "station", "snr": "v3_snr"})[["id", "station", "day", "v3_snr"]]
        M = M[M.day >= "2016-01-01"]
        md = {d: g.drop(columns="day") for d, g in M.groupby("day")}
        with Pool(16, initializer=init, initargs=(md,)) as p:
            R = pd.concat([x.assign(day=d) for d, x in zip(sorted(md), p.imap(one, sorted(md), chunksize=10)) if x is not None], ignore_index=True)
        R.to_parquet(CACHE, index=False)
    R = pd.read_parquet(CACHE)
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"))
    sd["station"] = sd.net + "." + sd.sta
    ok = set(zip(sd.station[sd.usable], sd.day[sd.usable]))
    R = R[[k in ok for k in zip(R.station, R.day)]]
    R["vote"] = np.array(["eq", "px", "su"])[R[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1)]
    R["month"] = R.day.str[:7]
    G = R.groupby(["station", "month"]).agg(n=("vote", "size"), su=("vote", lambda v: (v == "su").mean()),
                                            px=("vote", lambda v: (v == "px").mean()), eq=("vote", lambda v: (v == "eq").mean())).reset_index()
    G.to_csv(os.path.join(TR, "vote_months.csv"), index=False)
    T, out = [f"v3-su detections (snr >= {SNR}) with a v13 row on usable station-days: {len(R)}; stations {R.station.nunique()}",
              "per station: best single step in the monthly v13 su share 2018-2025 (months with n >= 30), share before -> after, "
              "and yearly v13 su share 2018 ... 2025"], {}
    for s, g in G[(G.month >= "2018-01") & (G.n >= MIN_N)].groupby("station"):
        g = g.sort_values("month").reset_index(drop=True)
        if len(g) < 30:
            continue
        y, w = g.su.to_numpy(), g.n.to_numpy()
        best = None
        for k in range(6, len(g) - 6):
            a, b = np.average(y[:k], weights=w[:k]), np.average(y[k:], weights=w[k:])
            sse = np.sum(w[:k] * (y[:k] - a) ** 2) + np.sum(w[k:] * (y[k:] - b) ** 2)
            if best is None or sse < best[0]:
                best = (sse, k, a, b)
        sse0 = np.sum(w * (y - np.average(y, weights=w)) ** 2)
        _, k, a, b = best
        yr = R[R.station == s].assign(y=lambda x: x.day.str[:4]).groupby("y").vote.apply(lambda v: (v == "su").mean())
        out[s] = dict(step_month=g.month[k], before=round(a, 3), after=round(b, 3), sse_gain=round(1 - best[0] / sse0, 3),
                      yearly=yr.round(3).to_dict(), n=int(w.sum()))
        T.append(f"  {s:8s} step {g.month[k]}  {a:.2f} -> {b:.2f}  (explains {1 - best[0] / sse0:.0%})   " +
                 " ".join(f"{y_[2:]}:{v:.2f}" for y_, v in yr.items() if y_ >= "2018"))
    T.append("\nall stations pooled, v13 su share by quarter (v3-su detections):")
    Rq = R[R.day >= "2018-01-01"].assign(q=lambda x: pd.PeriodIndex(x.day, freq="Q").astype(str))
    qq = Rq.groupby("q").vote.apply(lambda v: (v == "su").mean())
    T += [f"  {q}: {v:.2f}  (n={int((Rq.q == q).sum())})" for q, v in qq.items()]
    open(os.path.join(TR, "vote_months.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "vote_months.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
