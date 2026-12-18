# Assemble the association explainer (explainer.html from template.html, English explainer_en.html from template_en.html; index.html is the progress report, build_report.py): template.html + the blast example from data/label_rules/assoc_example.json
# (written by data/label_rules/export_assoc_example.py). Run from the repo root.
import json, base64
A=json.load(open('data/label_rules/assoc_example.json'))
D=dict(lid=A['lid'],etype=A['etype'],t=A['t'],dets=A['dets'],recs=A['recs'],
       check={k:dict(label=v['label'],sums=v['sums'],chosen=sorted(map(int,v['chosen']))) for k,v in A['modes'].items()},
       env=json.load(open('data/label_rules/env_example.json')),
       ghost=json.load(open('data/label_rules/phase3/ghost_summary.json')),
       mg=json.load(open('data/label_rules/merge_example.json')),  # mg: export_merge_example.py (amploc env)
       story=json.load(open('data/label_rules/story.json')),       # story + basemap crops: export_story.py (amploc env)
       bm={k:'data:image/jpeg;base64,'+base64.b64encode(open(f'dashboard/association/story_basemap_{k}.jpg','rb').read()).decode() for k in ('light','dark')})  # env: export_env_example.py, ghost: ghost_count.py (both in data/label_rules, amploc env)
for src,out in (('template.html','explainer.html'),('template_en.html','explainer_en.html')):
    html=open(f'dashboard/association/{src}').read().replace('/*__DATA__*/',json.dumps(D,separators=(',',':')))
    open(f'dashboard/association/{out}','w').write(html); print(out,len(html))
