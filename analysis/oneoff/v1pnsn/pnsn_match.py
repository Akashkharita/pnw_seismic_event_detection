import numpy as np, pandas as pd
LO, HI, SHIFTS = -15, 30, (-3000, -1700, 1700, 3000)
def load():
    """PNSN Rainier-region events matched to the final catalog with a -15..+30 s window (nearest catalog event)."""
    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref"]]
    L["tc"] = pd.to_datetime(L.tref, utc=True, format="ISO8601").values.astype("datetime64[ns]").astype("int64") / 1e9
    L = L.sort_values("tc"); tc = L.tc.to_numpy(); ids = L.id.to_numpy()
    lab = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label"]).set_index("id").label
    m = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    reg = ((m.etype == "eq") & (m.dist <= 75)) | ((m.etype == "px") & m.dist.between(20, 100)) | ((m.etype == "su") & (m.dist <= 20))
    m = m[reg].copy()
    exp = pd.to_datetime(m.t0, utc=True, format="ISO8601").values.astype("datetime64[ns]").astype("int64") / 1e9 + m.tt.to_numpy()
    def nearest(e):
        i0, i1 = np.searchsorted(tc, e + LO), np.searchsorted(tc, e + HI, side="right"); out = np.full(len(e), -1)
        for k in np.where(i1 > i0)[0]: out[k] = i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - e[k])))
        return out
    b = nearest(exp); m["cat_id2"] = np.where(b >= 0, ids[np.maximum(b, 0)], None)
    m["final"] = m.cat_id2.map(lab).fillna("missed")
    ch = np.zeros(len(m))
    for s in SHIFTS: ch += (nearest(exp + s) >= 0)
    m["chance"] = ch / len(SHIFTS)                       # per-event chance of a random match at this time of day / era
    m["row"] = np.where(m.etype == "eq", np.where(m.dist <= 22, "eq_in", "eq_out"), m.etype)
    return m
