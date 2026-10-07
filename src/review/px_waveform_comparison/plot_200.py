import pandas as pd, numpy as np, pickle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import hilbert, spectrogram
from scipy.stats import mannwhitneyu
OLD='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/64112375-669e-437e-92a2-931effe0f53a/scratchpad/wf/'
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf2/'
SP='/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/c560f49b-55e3-4adc-8ccc-d99910dd6b87/scratchpad/wf3/'
W=sum((pickle.load(open(SP+f'wave_{g}.pkl','rb')) for g in 'ABCDE'),[]); FS=100
F=np.linspace(1,20,200)
rows=[]
for w in W:
    x=w['x']; env=np.convolve(np.abs(hilbert(x)),np.ones(FS)/FS,'same')
    lim=150*FS; p=int(np.argmax(env[:lim])); pk=env[p]; noise=np.percentile(env,10)
    th=max(0.2*pk,2*noise)
    on=p
    while on>0 and env[on]>th: on-=1
    en=p
    while en<len(env)-1 and env[en]>th: en+=1
    seg=x[max(on-FS,0):en+FS]
    A=np.abs(np.fft.rfft(seg*np.hanning(len(seg)))); f=np.fft.rfftfreq(len(seg),1/FS)
    fi=np.log10(A[(f>=10)&(f<=20)].mean()/A[(f>=1)&(f<=5)].mean())
    spec=np.interp(F,f,A); spec/=spec.max()
    e=np.full(100*FS,np.nan); lo=p-20*FS; s0=max(lo,0); e[s0-lo:s0-lo+len(env[s0:p+80*FS])]=env[s0:p+80*FS]/pk
    rows.append(dict(group=w['group'],id=w['id'],sta=w['sta'],snr=pk/noise,dur=(en-on)/FS,rise=(p-on)/FS,fi=fi,peak_t=p/FS,spec=spec,envst=e,x=x,pk=p))
R=pd.DataFrame(rows); R=R[R.snr>=5]
print(R.groupby('group').agg(n=('id','size'),snr=('snr','median'),dur=('dur','median'),rise=('rise','median'),fi=('fi','median')).round(2))
for m in ['dur','rise','fi']:
    for a,g in [('A','B'),('A','C'),('A','D'),('E','A'),('E','B'),('E','C'),('E','D')]:
        print(m,a,'vs',g,'p=%.2g'%mannwhitneyu(R[R.group==a][m],R[R.group==g][m]).pvalue)
print(R.groupby('group').sta.value_counts().unstack().fillna(0))
from statsmodels.stats.multitest import multipletests
ps=[(m,a,g,mannwhitneyu(R[R.group==a][m],R[R.group==g][m]).pvalue) for m in ['dur','rise','fi'] for a,g in [('A','B'),('A','C'),('A','D'),('E','A'),('E','B'),('E','C'),('E','D')]]
adj=multipletests([p[3] for p in ps],method='holm')[1]
print('Holm-adjusted (21 tests):'); [print(f'  {m:4s} {a} vs {g}: p={p:.2g}  p_holm={q:.2g}') for (m,a,g,p),q in zip(ps,adj)]
R.drop(columns=['spec','envst','x']).to_csv(SP+'metrics_200.csv',index=False)

G={'A':dict(name='A · Suspect px near summit',sub='QuakeXNet px, ≤5 km, no PNSN match',c='#eb6834',ls='-'),
   'B':dict(name='B · PNSN explosions',sub='quarry blasts, ≤50 km',c='#2a78d6',ls='-'),
   'C':dict(name='C · PNSN surface events',sub='analyst-labelled su, ≤10 km',c='#1baf7a',ls='-'),
   'D':dict(name='D · Small QuakeXNet su',sub='same size as A, no PNSN match',c='#1baf7a',ls='--'),
   'E':dict(name='E · Tie px+su → now su',sub='px/su vote tie, ≤5 km, no PNSN match',c='#8a5cc7',ls='-')}
INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'
plt.rcParams.update({'font.size':9,'axes.edgecolor':INK2,'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(20,15),facecolor='#fcfcfb')
gs=GridSpec(3,5,height_ratios=[2.3,0.9,1.1],hspace=0.38,wspace=0.25,figure=fig)
t=np.arange(180*FS)/FS
for j,g in enumerate('ABCDE'):
    sub=R[R.group==g]
    ax=fig.add_subplot(gs[0,j]); ex=sub.head(10)
    for i,(_,r) in enumerate(ex.iterrows()):
        sh=int(r.pk-30*FS); xx=r.x[max(sh,0):sh+100*FS]; tt=np.arange(len(xx))/FS-30+(0 if sh>=0 else -sh/FS)
        ax.plot(tt,xx/np.abs(xx).max()*0.45-i,color=G[g]['c'],lw=0.5)
        ax.text(70,-i+0.15,f"{r.sta}",fontsize=7,color=INK2,ha='right')
    ax.set_xlim(-30,70); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_title(G[g]['name'],loc='left',fontsize=11,color=INK,fontweight='bold',pad=18); ax.text(0,1.008,G[g]['sub'],transform=ax.transAxes,fontsize=8.5,color=INK2,va='bottom')
    ax.set_xlabel('Time from envelope peak (s)'); ax.axvline(0,color=GRID,lw=1,zorder=0)
    # spectrogram of median-duration event
    r=sub.iloc[(sub.dur-sub.dur.median()).abs().argsort().iloc[0]]
    ax2=fig.add_subplot(gs[1,j]); sh=int(r.pk-30*FS); xx=r.x[max(sh,0):sh+100*FS]
    f_,t_,Sx=spectrogram(xx,FS,nperseg=256,noverlap=230)
    ax2.pcolormesh(t_-30,f_,10*np.log10(Sx+1e-20),cmap='Greys',shading='auto',vmin=np.percentile(10*np.log10(Sx+1e-20),40))
    ax2.set_ylim(1,20); ax2.set_xlim(-30,70); ax2.set_ylabel('Hz' if j==0 else '')
    ax2.set_title(f'Median-duration example ({r.sta}, {r.dur:.0f} s)',loc='left',fontsize=8.5,color=INK2)
# summary row
axE=fig.add_subplot(gs[2,0]); axS=fig.add_subplot(gs[2,1]); axD=fig.add_subplot(gs[2,2]); axF=fig.add_subplot(gs[2,3]); axR=fig.add_subplot(gs[2,4])
te=np.arange(100*FS)/FS-20
for g in 'ABCDE':
    sub=R[R.group==g]; E=np.vstack(sub.envst.values); S=np.vstack(sub.spec.values)
    axE.plot(te,np.nanmedian(E,0),color=G[g]['c'],ls=G[g]['ls'],lw=2,label=g)
    axS.plot(F,np.median(S,0),color=G[g]['c'],ls=G[g]['ls'],lw=2,label=g)
for ax,tl,xl in [(axE,'Median envelope (peak = 1)','Time from peak (s)'),(axS,'Median amplitude spectrum','Frequency (Hz)')]:
    ax.set_title(tl,loc='left',fontsize=10,color=INK,fontweight='bold'); ax.set_xlabel(xl); ax.grid(color=GRID,lw=0.6); ax.set_axisbelow(True)
axE.set_xlim(-20,80)
axS.legend(frameon=False,fontsize=8.5,handlelength=2.5,labels=['A suspect px','B PNSN px','C PNSN su','D small su','E tie → su'])
for ax,m,tl in [(axD,'dur','Signal duration (s)'),(axR,'rise','Rise time (s)'),(axF,'fi','Frequency index  log₁₀(A₁₀₋₂₀ / A₁₋₅)')]:
    for k,g in enumerate('ABCDE'):
        v=R[R.group==g][m].values; jit=np.random.default_rng(k).uniform(-0.18,0.18,len(v))
        ax.scatter(k+jit,v,s=14,color=G[g]['c'],alpha=0.55,edgecolor='none')
        ax.plot([k-0.28,k+0.28],[np.median(v)]*2,color=INK,lw=2)
        ax.text(k+0.3,np.median(v),f"{np.median(v):.{0 if m=='dur' else 2}f}",fontsize=8,color=INK,va='center')
    ax.set_xticks(range(5)); ax.set_xticklabels(list('ABCDE')); ax.set_title(tl,loc='left',fontsize=10,color=INK,fontweight='bold'); ax.grid(axis='y',color=GRID,lw=0.6); ax.set_axisbelow(True)
axD.set_ylim(0,40); axR.set_ylim(0,15)
fig.suptitle('Are near-summit "explosions" really explosions?  Waveforms at summit stations (STAR / RCM, EHZ, 1–20 Hz), 2015–2022',x=0.06,ha='left',fontsize=14,color=INK,fontweight='bold',y=0.935)
kept=', '.join(f'{g} {n}' for g,n in R.group.value_counts().sort_index().items())
fig.text(0.06,0.915,f'Random sample of 200 events per group; SNR ≥ 5 kept ({kept}). Black bar = median. A and D are size-matched on station count; E (px/su ties relabelled to su by max probability) is not. Blasts are ~37 km away, so path attenuation should make B lower-frequency, not higher.',fontsize=9.5,color=INK2)
fig.savefig(SP+'px_waveform_comparison_200.png',dpi=130,bbox_inches='tight',facecolor=fig.get_facecolor())
