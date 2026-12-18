import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/subtype"); import loud_infra as LI
D = pd.read_csv(sys.argv[1]).set_index("id")
ok = lambda n: D[f"{n}_lat"].notna() & ~D[f"{n}_edge"].fillna(True).astype(bool)
m = ok("times") & ok("baz"); X = D[m]
def d2(a, b): return LI.km(X[f"{a}_lat"], X[f"{a}_lon"], X[f"{b}_lat"], X[f"{b}_lon"]).to_numpy() ** 2
P = {("cat", "times"): d2("cat", "times"), ("cat", "baz"): d2("cat", "baz"), ("times", "baz"): d2("times", "baz")}
def hat(idx, f=np.median):
    a, b, c = (f(P[k][idx]) for k in [("cat", "times"), ("cat", "baz"), ("times", "baz")])
    return {"cat": (a + b - c) / 2, "times": (a + c - b) / 2, "baz": (b + c - a) / 2}
rng = np.random.default_rng(0); n = len(X)
for f, nm in [(np.median, "median of d^2"), (lambda v: np.mean(np.clip(v, 0, 36)), "mean of d^2 (capped 6 km)")]:
    h = hat(np.arange(n), f); B = [hat(rng.integers(0, n, n), f) for _ in range(2000)]
    print(f"{nm}, n {n}: " + "; ".join(f"{k} err ~{np.sqrt(max(v, 0)):.2f} km [{np.sqrt(max(np.percentile([b[k] for b in B], 5), 0)):.2f}-{np.sqrt(max(np.percentile([b[k] for b in B], 95), 0)):.2f}]" for k, v in h.items()))
    # joint combines times + baz; if their errors are independent, expected joint err^2 ~ 1/(1/e_t^2 + 1/e_b^2)
    et, eb = h["times"], h["baz"]
    if et > 0 and eb > 0: print("   expected joint error if independent ~", round(float(np.sqrt(1 / (1 / et + 1 / eb))), 2), "km")
