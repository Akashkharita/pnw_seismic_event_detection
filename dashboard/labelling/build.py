# Assemble the explainer page: template + app.js + data (summary.json, example traces trimmed to the display range,
# assoc_example.json for stage 4b from data/label_rules/export_assoc_example.py,
# gpu_rerun.json for stage 4d from data/label_rules/export_gpu_rerun.py,
# catalog_v2.json for stage 9 from data/label_rules/export_catalog_v2.py,
# shift_test.json for stage 10 from data/label_rules/export_shift_test.py).
import json
T=open('dashboard/labelling/template.html').read()
S=open('dashboard/labelling/summary.json').read()
E=json.load(open('data/label_rules/example_traces.json'))
for e in E:
    for t in e['traces']:
        P=t['probs']
        if P and 't' in P:
            keep=[i for i,x in enumerate(P['t']) if -110<=x<=260]
            for k in list(P): P[k]=[P[k][i] for i in keep]
html=T.replace('/*__SUMMARY__*/',S).replace('/*__EXAMPLES__*/',json.dumps(E,separators=(',',':'))).replace('/*__ASSOC__*/',open('data/label_rules/assoc_example.json').read()).replace('/*__GPU__*/',open('data/label_rules/gpu_rerun.json').read()).replace('/*__CATALOG__*/',open('data/label_rules/catalog_v2.json').read()).replace('/*__SHIFT__*/',open('data/label_rules/shift_test.json').read()).replace('/*__APP__*/',open('dashboard/labelling/app.js').read())
open('dashboard/labelling/index.html','w').write(html); print(len(html))
