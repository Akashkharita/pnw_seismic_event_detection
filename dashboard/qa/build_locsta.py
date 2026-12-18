"""data/locsta.json for the 'loc-stations' card: location error of the real-location PNSN su with all stations vs the
16 v3 stations (from /data/wsd01/ak287/locate/sta16_test/compare.json, scratchpad sta16_compare.py)."""
import json
J = json.load(open("/data/wsd01/ak287/locate/sta16_test/compare.json"))
pairs = {}
for m in ["onset_median", "a4", "enveloc"]:
    a, v = J["errors"][m]["all"], J["errors"][m]["v3"]
    pairs[m] = [[round(a[k], 2), round(v[k], 2)] for k in a if k in v]
json.dump(dict(summary=J["summary"], pairs=pairs), open("data/locsta.json", "w"))
print({m: len(p) for m, p in pairs.items()})
