import sys, os, time, json, pandas as pd
sys.path.insert(0, "src/subtype"); import infra_fstat as X
E = pd.read_csv(os.path.join(X.O, "events.csv"))
for r in E.to_dict("records"):
    if os.path.exists(os.path.join(X.O, "rows", f"{r['id']}.json")): continue
    t = time.time(); X._beam_cached(r); print(r["id"], r["cls"], round(time.time() - t), "s", flush=True)
print("REDO_DONE", flush=True)
