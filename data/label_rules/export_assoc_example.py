import json
exec(open('data/label_rules/find_assoc_example.py').read().split("cands=[]")[0])
i=1663; e=ev[i]; d=D[i].copy()
d['id']=range(len(d))
modes={'start':('ts',120,None),'peak':('tp',60,None),'snr':('tp',60,10)}
out=dict(lid=int(e['lid']),etype=e['etype'],t=str(e['t']),modes={})
for k,(key,W,sw) in modes.items():
    lab,m,s=full(d,key,W,sw)
    # window: cluster anchor = min key among cluster members (all detections in cluster, before dedup)
    a=assoc(d.copy(),key,W); cid=a[a.id==m.id.iloc[0]].cid.iloc[0]; anc=a[a.cid==cid][key].min()
    out['modes'][k]=dict(label=lab,sums=[round(float(x),3) for x in s],lo=float(anc-20),hi=float(anc+W+20),
        chosen={int(r.id):round(float(r.w),3) for r in m.itertuples()},
        incluster=[int(x) for x in a[a.cid==cid].id])
stas=sorted(set(d.sta)|{r['sta'] for r in e['recs']})
recs=[]
for r in e['recs']:
    if r['sta'] not in set(d.sta): continue
    msk=(r['t']>=-160)&(r['t']<=260)
    recs.append(dict(sta=r['sta'],snr=None if r['snr']!=r['snr'] else round(float(r['snr']),2),t=[round(float(x),1) for x in r['t'][msk]],
        **{c:[round(float(x),3) for x in r[c+'_s'][msk]] for c in CL}))
out['recs']=recs
out['dets']=[dict(id=int(r.id),sta=r.sta,cls=r.cls,ts=round(float(r.ts),1),tp=round(float(r.tp),1),mx=round(float(r.mx),3),snr=None if r.snr!=r.snr else round(float(r.snr),2)) for r in d.itertuples()]
json.dump(out,open('data/label_rules/assoc_example.json','w'))
print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='incluster'} for k,v in out['modes'].items()},indent=0))
print(len(recs),'stations',len(out['dets']),'dets'); print(d.sort_values('ts')[['id','sta','cls','ts','tp','mx','snr']].round(2).to_string())
