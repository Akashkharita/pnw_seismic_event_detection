# Envelope of the association example (uw evid 30148) for the "Group A: real or ghost?" section of
# dashboard/association. Reads phase3/env/30148.pkl (1 s mean-square bins of Z 1-20 Hz, t0-400..t0+300).
# Output: env_example.json with log10(rms / pre-event noise) per station on [-150, 200] s.
# Noise = median rms in [-400, -150) s. Run from the repo root with the amploc env.
import json, pickle, numpy as np
A=json.load(open('data/label_rules/assoc_example.json'))
E=pickle.load(open(f"data/label_rules/phase3/env/{A['lid']}.pkl",'rb'))
t=np.arange(E['t0_bin'],E['t0_bin']+700); keep=(t>=-150)&(t<=200)
stas={d['sta'] for d in A['dets']}; out=dict(t0=-150,env={})
for s,m in E['ms'].items():
    if s not in stas: continue
    r=np.sqrt(m.astype(float)); n=np.nanmedian(r[(t>=-400)&(t<-150)])
    out['env'][s]=[None if v!=v else round(float(v),2) for v in np.log10(r[keep]/n)]
json.dump(out,open('data/label_rules/env_example.json','w'),separators=(',',':'))
print(len(out['env']),'stations')
