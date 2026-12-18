"""River basins around Rainier from the NPS 2021 glacier outlines, and a test of how often our locations land in the same
glacier / side / basin as PNSN's real (not station-pinned) locations.

The outlines' own Watershed_ field is misaligned (e.g. Emmons under Cowlitz), so glaciers are grouped by hand into the five
main rivers: White (NE), Cowlitz (SE), Nisqually (S), Puyallup incl. Mowich (W), Carbon (N). A point gets the basin of the
nearest named glacier (perennial 'Snow' patches and the Columbia Crest summit ice left out), at any distance.

  ~/miniconda3/envs/surface/bin/python src/trends/basins.py
Same / neighbouring / farther unit and chance (labels shuffled across events), on the PNSN-flank events.
Out: data/trends/basin_match.json, basin_match_refs.csv
"""
import os, sys, json
import numpy as np, pandas as pd
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import south_flank as SF
from sectors import sector, SECTORS

BASIN = {"White": ["Emmons", "Winthrop", "Fryingpan", "Inter", "Sarvent"],
         "Cowlitz": ["Cowlitz", "Ingraham", "Whitman", "Ohanapecosh", "Stevens"],
         "Nisqually": ["Nisqually", "Wilson", "Van Trump", "Kautz", "Pyramid", "Success", "S. Tahoma", "Muir", "Paradise", "Turtle"],
         "Puyallup": ["Tahoma", "Puyallup", "N. Mowich", "S. Mowich", "Edmunds", "Flett"],
         "Carbon": ["Carbon", "Russell", "Liberty Cap"]}
ORDER = ["White", "Cowlitz", "Nisqually", "Puyallup", "Carbon"]          # clockwise from NE, so neighbours are adjacent
OF = {g: b for b, gs in BASIN.items() for g in gs}
REF = "/data/wsd01/ak287/locate/uncert"


def nearest_glacier(x, y, G):
    """Name of the glacier a point is in, else the nearest one (vertex distance), skipping snow patches and summit ice."""
    pts = np.c_[x, y]; out = np.full(len(x), None, object); best = np.full(len(x), np.inf)
    for name, ring in G:
        if name not in OF:
            continue
        d = np.min(np.hypot(pts[:, None, 0] - ring[None, ::2, 0], pts[:, None, 1] - ring[None, ::2, 1]), 1)
        d[Path(ring).contains_points(pts)] = 0
        k = d < best; out[k] = name; best[k] = d[k]
    return out


def basin(x, y, G):
    g = nearest_glacier(x, y, G)
    return np.array([OF[v] for v in g], object), g


def refs():
    """189 PNSN su with a real location: PNSN and catalog (onset-median) positions in km from the summit."""
    R = pd.read_csv(f"{REF}/ref_errors.csv"); e = R[(R.cls == "su") & (R.method == "onset_median") & R.err_km.notna()]
    P = pd.read_csv(f"{REF}/ref_pnsn.csv"); P = P[P.cat_id.isin(e.id)][["cat_id", "lat", "lon"]].drop_duplicates("cat_id")
    c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "lat", "lon"])
    m = P.merge(c[c.id.isin(e.id)], left_on="cat_id", right_on="id", suffixes=("_p", "_c"))
    for s in "pc":
        m[f"x_{s}"] = (m[f"lon_{s}"] - SF.SUMMIT[1]) * SF.KX; m[f"y_{s}"] = (m[f"lat_{s}"] - SF.SUMMIT[0]) * SF.KY
    return m


def main():
    G = SF.glaciers(); m = refs()
    for s in "pc":
        m[f"b_{s}"], m[f"g_{s}"] = basin(m[f"x_{s}"].to_numpy(), m[f"y_{s}"].to_numpy(), G)
        m[f"s_{s}"], _ = sector(m[f"lat_{s}"], m[f"lon_{s}"])
    so = [s[0] for s in SECTORS]
    nb = lambda a, b, o: a in o and b in o and abs(o.index(a) - o.index(b)) in (1, len(o) - 1)
    out = {"n": len(m), "n_flank": int(m.s_p.isin(so).sum())}
    for unit, a, b, o in (("glacier", "g_p", "g_c", None), ("side", "s_p", "s_c", so), ("basin", "b_p", "b_c", ORDER)):
        k = m[m.s_p.isin(so)]                    # same events for every unit: PNSN location on a flank (1.5-9 km out)
        same = float((k[a] == k[b]).mean())
        nei = float(np.mean([nb(p, q, o) for p, q in zip(k[a], k[b])])) if o else None
        out[unit] = dict(n=len(k), units=len(o) if o else int(k[a].nunique()), same=round(same, 3), neighbour=None if nei is None else round(nei, 3))
        # chance: shuffle our labels across events (keeps both marginals)
        bs = np.random.default_rng(1); bt = [float((lambda h: (h[a] == h[b]).mean())(k.iloc[bs.integers(0, len(k), len(k))])) for _ in range(2000)]
        out[unit]["same_90"] = [round(float(np.percentile(bt, 5)), 3), round(float(np.percentile(bt, 95)), 3)]
        rng = np.random.default_rng(0); sh = [float((k[a].to_numpy() == rng.permutation(k[b].to_numpy())).mean()) for _ in range(2000)]
        out[unit]["chance"] = round(float(np.mean(sh)), 3)
        print(unit, out[unit])
    out["basin_table"] = pd.crosstab(m.b_p, m.b_c).to_dict()
    print(pd.crosstab(m.b_p, m.b_c))
    json.dump(out, open(os.path.join(HERE, "..", "..", "data/trends/basin_match.json"), "w"), indent=1)
    m.to_csv(os.path.join(HERE, "..", "..", "data/trends/basin_match_refs.csv"), index=False)


if __name__ == "__main__":
    main()
