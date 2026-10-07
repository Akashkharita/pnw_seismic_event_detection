import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf3/'
X=pd.read_pickle(SP+'season_X.pkl')
C={'A':'#eb6834','E':'#8a5cc7','D':'#1baf7a','B':'#2a78d6'}
LB={'A':'A suspect px','E':'E tie → su','D':'D small su (control)','B':'B PNSN blasts'}
INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'
plt.rcParams.update({'font.size':9,'axes.edgecolor':INK2,'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,3,figsize=(16,8.5),facecolor='#fcfcfb'); fig.subplots_adjust(hspace=0.45,wspace=0.25)
rng=np.random.default_rng(0)
def boot_ratio(g,col,bins):
    a=X[X.group==g][col].values; d=X[X.group=='D'][col].values
    pd_=np.array([(d==b).mean() for b in bins]); out=[]
    for _ in range(500):
        s=rng.choice(a,len(a)); out.append([(s==b).mean() for b in bins]/pd_)
    return np.percentile(out,[5,95],axis=0)
for r,(col,bins,xl) in enumerate([('month',range(1,13),'Month'),('hour',range(24),'Local hour (Pacific)')]):
    bins=list(bins)
    for g in ['B','D','A','E']:
        v=X[X.group==g][col].value_counts(normalize=True).reindex(bins,fill_value=0)
        ax[r,0].plot(bins,v.values,color=C[g],lw=2 if g!='D' else 2.5,ls='--' if g=='D' else '-',label=LB[g])
    ax[r,0].set_title(f'Share of events by {xl.lower()}',loc='left',fontweight='bold',color=INK); ax[r,0].set_xlabel(xl)
    for k,g in enumerate(['A','E']):
        a=X[X.group==g][col].value_counts(normalize=True).reindex(bins,fill_value=0); d=X[X.group=='D'][col].value_counts(normalize=True).reindex(bins)
        lo,hi=boot_ratio(g,col,bins)
        axx=ax[r,1+k]; axx.fill_between(bins,lo,hi,color=C[g],alpha=0.2,lw=0); axx.plot(bins,a/d,color=C[g],lw=2,marker='o',ms=3)
        axx.axhline(1,color=INK2,lw=1,ls=':'); axx.set_ylim(0,2.4)
        axx.set_title(f'{LB[g]} ÷ small su, by {xl.lower()}',loc='left',fontweight='bold',color=INK); axx.set_xlabel(xl)
        axx.text(0.01,0.97,'>1 = more common than small su; band = 90% bootstrap',transform=axx.transAxes,fontsize=8,color=INK2,va='top')
    for a_ in ax[r]: a_.grid(color=GRID,lw=0.6); a_.set_axisbelow(True); a_.set_xticks(bins[::1 if col=='month' else 3])
ax[0,0].legend(frameon=False,fontsize=8.5)
n=X.group.value_counts()
fig.suptitle('When do near-summit px and px/su-tie events happen? (≤5 km, 2015–2022, no PNSN match)',x=0.06,ha='left',fontsize=13,fontweight='bold',color=INK,y=0.99)
fig.text(0.06,0.945,f"Full pools: A {n['A']}, E {n['E']}, D {n['D']:,}, B {n['B']}. Ratio to small su (same place, same station count) cancels station outages and network changes. Weekday 08–17 share: A {X[X.group=='A'].work.mean():.0%}, E {X[X.group=='E'].work.mean():.0%}, D {X[X.group=='D'].work.mean():.0%}, B {X[X.group=='B'].work.mean():.0%} (uniform 27%).",fontsize=9,color=INK2)
fig.savefig('season_hour.png',dpi=120,bbox_inches='tight',facecolor=fig.get_facecolor())
