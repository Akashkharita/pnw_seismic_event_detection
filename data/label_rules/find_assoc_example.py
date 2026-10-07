import pickle
src=open('data/label_rules/phase2_assoc_blind.py').read()
exec(src[:src.index("results=[];cache={}")])
def full(d,key,W,snr_w=None):
    if not len(d): return None
    a=assoc(d.copy(),key,W); a=a.sort_values('mx',ascending=False).drop_duplicates(['cid','sta'])
    n=a.groupby('cid').sta.nunique(); ok=n[n>=3].index
    if not len(ok): return None
    hit=a[a.cid.isin(ok)&(a.tp>=-30)&(a.tp<=120)].groupby('cid').size()
    if not len(hit): return None
    c=hit.reindex(ok).fillna(0); best=c[c==c.max()].index; best=n.loc[best].idxmax()
    m=a[a.cid==best].copy(); w=np.ones(len(m))
    if snr_w: s=m.snr.fillna(3).values; w=np.clip(np.log10(np.maximum(s,1))/np.log10(snr_w),0,1)
    m['w']=w; s=np.array([(m.mx.values*w)[m.cls.values==cc].sum() for cc in CL])
    return CL[int(s.argmax())],m,s
cands=[]
for i in np.where(te)[0]:
    o=full(D[i],'ts',120); nw=full(D[i],'tp',60,10)
    if o and nw and o[0]!=y[i] and nw[0]==y[i] and y[i]=='px':
        cands.append((i,len(D[i]),len(o[1]),len(nw[1]),E.lid[i],o[0],nw[0]))
print(len(cands))
for c in sorted(cands,key=lambda c:c[2])[:40]: print(c)
pickle.dump(dict(cands=cands),open('data/label_rules/phase2/assoc_example_cands.pkl','wb'))
