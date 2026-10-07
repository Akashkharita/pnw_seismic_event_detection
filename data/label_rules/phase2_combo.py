# Phase 2 combos: peak-time association stacked with SNR weighting / SNR filter; fixed windows chosen from phase2_analyze.
# Test = 2018-2022, bootstrap CI vs baseline. Run with the amploc env.
src=open('data/label_rules/phase2_analyze.py').read()
exec(src[:src.index("evaluate('baseline'")])
evaluate('baseline','baseline',BASE)
PK=dict(BASE,assoc='peak',lo=-20,hi=60)
evaluate('peak[-20,60]','c',PK)
for w in [10,30]: evaluate(f'peak+snr_w{w}','c',dict(PK,snr_w=w))
for s in [2,3]: evaluate(f'peak+snr>={s}','c',dict(PK,snr_min=s))
evaluate('peak+snr_w10+peak0.7','c',dict(PK,snr_w=10,peak=.7))
b0=cache['baseline'][0]; idx=np.where(te)[0]
for nm in [k for k in cache if k!='baseline']:
    lab=cache[nm][0]; d=[]
    for _ in range(500):
        i=rng.choice(idx,len(idx)); yy=y[i]
        f=lambda pp: np.mean([2*((pp==c)&(yy==c)).sum()/max((pp==c).sum()+(yy==c).sum(),1) for c in CL])
        d.append(f(lab[i])-f(b0[i]))
    print(f'{nm:28s} dF1 CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]')
# per-class confusion on test, baseline vs peak
for nm in ['baseline','peak[-20,60]','peak+snr_w10']:
    print(nm); print(pd.crosstab(y[te],cache[nm][0][te],rownames=['pnsn'],colnames=['model']))
pd.DataFrame(results).to_csv('data/label_rules/phase2/results_combo.csv',index=False)
