# Assemble the association explainer: template.html + the blast example from data/label_rules/assoc_example.json
# (written by data/label_rules/export_assoc_example.py). Run from the repo root.
import json
T=open('dashboard/association/template.html').read()
A=json.load(open('data/label_rules/assoc_example.json'))
D=dict(lid=A['lid'],etype=A['etype'],t=A['t'],dets=A['dets'],recs=A['recs'],
       check={k:dict(label=v['label'],sums=v['sums'],chosen=sorted(map(int,v['chosen']))) for k,v in A['modes'].items()})
html=T.replace('/*__DATA__*/',json.dumps(D,separators=(',',':')))
open('dashboard/association/index.html','w').write(html); print(len(html))
