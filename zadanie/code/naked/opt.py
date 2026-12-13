import sys
SYMX=sys.argv[1]
exec(open('aud.py').read().split("T=[]\nfor k,c_")[0])
i23,i24=[int(np.searchsorted(ts,pd.Timestamp(f'{y}-01-01').value//10**6)) for y in(2023,2024)]
def score(t):
    segs=[t[(t.ei>=a)&(t.ei<b)].pr.values for a,b in((0,i23),(i23,i24),(i24,i25))]
    if min(len(q) for q in segs)<12: return -1
    return min(pf(q) for q in segs)
# убрать дубли
uniq=[];sig_seen=[]
for c_ in sel:
    t=run(c_); key=tuple(t.ei.values[:50])
    if key in sig_seen: continue
    sig_seen.append(key); uniq.append(c_)
print(SYMX,'уникальных правил',len(uniq),'из',len(sel))
best=[]
for k,c_ in enumerate(uniq):
    base=run(c_); b0=score(base); cands=[(b0,c_,None,4,(0,0),None,'как было')]
    for sl in(0.02,0.03,0.04):
        for tp in(0.01,0.015,0.02,0.03):
            cc=c_[:8]+(sl,tp,c_[10])
            for off in(0.002,0.004,0.007,0.01):
                for wait in(4,8):
                    for be in((0,0),(0.01,0.002),(0.015,0.005)):
                        if be[0]>=tp: continue
                        t=run(cc,off,wait,be); s=score(t)
                        if s>0: cands.append((s,cc,off,wait,be,None,''))
    cands.sort(key=lambda x:-x[0]); s,cc,off,wait,be,_,_=cands[0]
    if off is None: off=cc[10]
    t=run(cc,off,wait,be); fbest=(s,None)
    nm,sd=cc[5],cc[6]; sgn=1 if sd=='LONG' else -1
    for f,v in F.items():
        q=np.nanquantile(v[t.s.values],[0.2,0.35,0.5,0.65,0.8])
        for th in q:
            for dr in(1,-1):
                ex=np.nan_to_num((v>=th) if dr==1 else (v<=th)).astype(bool)
                t2=run(cc,off,wait,be,ex)
                if len(t2[t2.ei<i25])<0.6*len(t[t.ei<i25]): continue
                s2=score(t2)
                if s2>fbest[0]*1.1: fbest=(s2,(f,dr,th))
    ex=None
    if fbest[1]: f,dr,th=fbest[1]; ex=np.nan_to_num((F[f]>=th) if dr==1 else (F[f]<=th)).astype(bool)
    tb=base; tn=run(cc,off,wait,be,ex)
    def d(t,m): X=t[m(t)]; return f'{len(X)}сд ст{(X.kd==-1).sum()} PF{pf(X.pr.values):.2f}'
    fdesc=f'{fbest[1][0]} {">=" if fbest[1][1]==1 else "<="} {fbest[1][2]:.2f}' if fbest[1] else 'нет'
    print(f'{k}. {c_[5][:32]} {sd[0]} | было SL{c_[8]*100:g}/TP{c_[9]*100:g}: обуч {d(tb,lambda t:t.ei<i25)} пров {d(tb,lambda t:t.ei>=i25)}')
    print(f'    стало SL{cc[8]*100:g}/TP{cc[9]*100:g} лимит {'рынок' if off<0 else '-%.1f%%'%(off*100)} ждать {wait}ч безубыток {be} фильтр {fdesc}: обуч {d(tn,lambda t:t.ei<i25)} пров {d(tn,lambda t:t.ei>=i25)}',flush=True)
    best.append((c_,tb,tn,score(tn)))
pickle.dump(best,open(f'opt_{SYMX}.pkl','wb'))
def nonover(S,maxpos=3):
    S=S.sort_values('ei'); keep=[];ends=[]
    for r in S.itertuples():
        ends=[e for e in ends if e>=r.ei]
        if len(ends)<maxpos: keep.append(r.Index);ends.append(r.xi)
    return S.loc[keep]
for lab,ix in(('БЫЛО',1),('СТАЛО',2)):
    A=nonover(pd.concat([b[ix] for b in best]).reset_index(drop=True))
    for per,m in(('обучение 2022-24',A.ei<i25),('проверка 2025-26',A.ei>=i25)):
        X=A[m]; e=500;pk=500;dd=0
        for p in X.pr.values: e*=1+0.05*10*p/100; pk=max(pk,e); dd=max(dd,1-e/pk)
        days=(i25 if 'обуч' in per else n-i25)/24
        print(f'{lab} {per}: {len(X)}сд ({len(X)/days:.1f}/д) стопов {(X.kd==-1).sum()} ({100*(X.kd==-1).mean():.0f}%) PF {pf(X.pr.values):.2f} $500→${e:,.0f} просадка {dd*100:.0f}%')
