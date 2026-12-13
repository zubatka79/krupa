import sys,os
SYMX=sys.argv[1]; sys.argv=['x',SYMX]
exec(open('prep.py').read())
import pickle,tv3
ALL=pickle.load(open(f'ALL1h_{SYMX}.pkl','rb'))
sel,P0=pickle.load(open(f'full1h_{SYMX}.pkl','rb'))
yr=pd.to_datetime(ts,unit='ms').year.values; i25=int(np.searchsorted(ts,pd.Timestamp('2025-01-01').value//10**6))
def pf(x): g=x[x>0].sum();l_=-x[x<=0].sum(); return g/max(l_,1e-9)
S_=pd.Series; d=np.diff(c,prepend=c[0]); g=S_(np.maximum(d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); ls=S_(np.maximum(-d,0)).ewm(alpha=1/14,adjust=False).mean().to_numpy(); rsi=100-100/(1+g/(ls+1e-12))
F=dict(rsi=rsi,adx=adx,atrp=atrp,d200=(c/e200-1)*100,ret24=S_(c).pct_change(24).to_numpy()*100,ret4=S_(c).pct_change(4).to_numpy()*100,
  btc24=S_(bc).pct_change(24).to_numpy()*100,vrel=df.volume.values/S_(df.volume.values).rolling(48).mean().to_numpy(),
  hi48=(c/S_(h).rolling(48).max().to_numpy()-1)*100,lo48=(c/S_(l).rolling(48).min().to_numpy()-1)*100,hour=hour.astype(float),
  body=(c-o)/(h-l+1e-12))
def run(c_,off=None,wait=4,be=(0,0),extra=None):
    nm,sd,fn,sl,tp,of=c_[5:]; sgn=1 if sd=='LONG' else -1; fl,fs=FL[fn]
    m=np.nan_to_num(ALL[(nm,sd)]).astype(bool)&(fl if sgn==1 else fs)
    if extra is not None: m=m&extra
    sig=np.where(m,sgn,0).astype(np.int8)
    ei,xi,_,pr,kd=trades4(arr,sig,800,n,sl,tp,0.005,96,1,of if off is None else off,wait,be[0],be[1])
    s=np.array([np.where(sig[:e]!=0)[0][-1] if (sig[:e]!=0).any() else e-1 for e in ei]) if len(ei) else ei
    return pd.DataFrame(dict(ei=ei,xi=xi,pr=pr-0.05,kd=kd,s=s,side=sgn))
T=[]
for k,c_ in enumerate(sel):
    t=run(c_); t['rule']=k; T.append(t)
T=pd.concat(T).sort_values('ei').reset_index(drop=True)
for f,v in F.items(): T[f]=v[T.s.values]
T['y']=yr[T.ei.values]; T['test']=T.ei>=i25
mfe=[];mae=[]
for r in T.itertuples():
    e=o[r.ei]; hh=h[r.ei:r.xi+1].max(); ll=l[r.ei:r.xi+1].min()
    mfe.append(((hh/e-1) if r.side==1 else (1-ll/e))*100); mae.append(((1-ll/e) if r.side==1 else (hh/e-1))*100)
T['mfe']=mfe; T['bars']=T.xi-T.ei
print(f'\n######## {SYMX}: {len(T)} сделок, стопов {(T.kd==-1).sum()}')
print('\n1) По правилам (обучение 2022-24 | проверка 2025-26):')
for k,c_ in enumerate(sel):
    X=T[T.rule==k]; a=X[~X.test]; b=X[X.test]
    print(f'  {k}. {c_[5][:34]:34s} {c_[6][0]} {c_[7][:12]:12s} SL{c_[8]*100:g}/TP{c_[9]*100:g} | обуч {len(a)}сд ст{(a.kd==-1).sum()} PF{pf(a.pr.values):.2f} | пров {len(b)}сд ст{(b.kd==-1).sum()} ({100*(b.kd==-1).mean():.0f}%) PF{pf(b.pr.values):.2f}')
st=T[T.kd==-1]
print(f'\n2) Стопы: {len(st)}. Из них сначала уходили в плюс ≥0.5%: {(st.mfe>=0.5).mean()*100:.0f}%, ≥1%: {(st.mfe>=1).mean()*100:.0f}%. Средняя длительность стопа {st.bars.mean():.0f} ч, тейка {T[T.kd==1].bars.mean():.0f} ч. Стоп в первые 4 часа: {(st.bars<=4).mean()*100:.0f}%')
print('\n3) Доля стопов по условиям входа (обучение / проверка), квартильно:')
for f in F:
    try: q=np.nanquantile(T[f],[0.25,0.5,0.75])
    except: continue
    b_=np.digitize(T[f],q); s1=[];s2=[]
    for j in range(4):
        X=T[(b_==j)]; s1.append(100*(X[~X.test].kd==-1).mean()); s2.append(100*(X[X.test].kd==-1).mean())
    print(f'  {f:6s} пороги {np.round(q,2)} | стопов %: обуч {np.round(s1).astype(int)} | пров {np.round(s2).astype(int)}')
# просадка
def eqc(P):
    e=500;pk=500;dd=0;ddi=(0,0);pki=0;path=[]
    for i,p in enumerate(P.pr.values):
        e*=1+0.05*10*p/100
        if e>pk: pk=e;pki=i
        if 1-e/pk>dd: dd=1-e/pk; ddi=(pki,i)
    return e,dd,ddi
P=P0.merge(T[['ei','rule','mfe','rsi','adx','d200','ret24','btc24']],on=['ei','rule'],how='left'); P['pr']=P.pr-0.05
e,dd,(a_,b_)=eqc(P)
D=P.iloc[a_:b_+1]; t0,t1=[pd.to_datetime(ts[D.ei.values[x]],unit='ms').strftime('%Y-%m-%d') for x in(0,-1)]
print(f'\n4) Худшая просадка {dd*100:.0f}%: {t0} → {t1}, {len(D)} сделок, стопов {(D.kd==-1).sum()}. Какие правила дали стопы:', D[D.kd==-1].rule.value_counts().to_dict())
pickle.dump(T,open(f'aud_{SYMX}.pkl','wb'))
