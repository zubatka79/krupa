import sys
SYMX=sys.argv[1]; sys.argv=['x',SYMX]
exec(open('/home/claude/naked/prep.py').read())
import pickle,os,time
t0=time.time()
pk=f'ALL1h_{SYMX}.pkl'
if os.path.exists(pk):
    ALL=pickle.load(open(pk,'rb'))
    import tv3; ALL.update(tv3.new3(o,h,l,c,df.volume.values.astype(float),ts))
else:
    import tv,tv2,div,pat; V=df.volume.values.astype(float)
    ALL=dict(base); ALL.update(tv.tv_signals(o,h,l,c,V)); ALL.update(tv2.tv2(o,h,l,c,V)); ALL.update(div.divs(o,h,l,c,V)); ALL.update(pat.patterns(o,h,l,c)); pickle.dump(ALL,open(pk,'wb'))
yr=pd.to_datetime(ts,unit='ms').year.values
i23=int(np.searchsorted(ts,pd.Timestamp('2023-01-01').value//10**6)); i24=int(np.searchsorted(ts,pd.Timestamp('2024-01-01').value//10**6)); i25=int(np.searchsorted(ts,pd.Timestamp('2025-01-01').value//10**6))
fd=pd.read_csv('/home/claude/full/e/funding_history.csv'); fd=fd[fd.symbol==SYMX].sort_values('timestamp_ms'); ft=fd.timestamp_ms.values; cf=np.r_[0,np.cumsum(fd.funding_rate.values)]
def fp(ei,xi,sd):
    if len(ft)==0: return np.zeros(len(ei))
    a=np.searchsorted(ft,ts[ei],side='right'); b=np.searchsorted(ft,ts[xi]+3600000,side='right'); return -sd*(cf[b]-cf[a])*100
def pf(x): g_=x[x>0].sum();l_=-x[x<=0].sum(); return g_/max(l_,1e-9)
EX=[(sl,tp,off) for sl in(0.02,0.03,0.04) for tp in(0.01,0.015,0.02,0.03) for off in(0.002,0.004)]
def trd(nm,sd,fn,sl,tp,off):
    sgn=1 if sd=='LONG' else -1; fl,fs=FL[fn]; m=np.nan_to_num(ALL[(nm,sd)]).astype(bool)&(fl if sgn==1 else fs); sig=np.where(m,sgn,0).astype(np.int8)
    ei,xi,_,pr,kd=trades4(arr,sig,800,n,sl,tp,0.005,96,1,off,4,0,0); return ei,xi,pr+fp(ei,xi,sgn),kd
cand=[]
for (nm,sd),m in ALL.items():
    sgn=1 if sd=='LONG' else -1; m=np.nan_to_num(m).astype(bool)
    for fn,(fl,fs) in FL.items():
        mm=m&(fl if sgn==1 else fs)
        if mm.sum()<60: continue
        sig=np.where(mm,sgn,0).astype(np.int8)
        for sl,tp,off in EX:
            ei,xi,_,pr,kd=trades4(arr,sig,800,n,sl,tp,0.005,96,1,off,4,0.0,0.0)
            if len(pr)<60: continue
            segs=[pr[(ei>=x)&(ei<y)] for x,y in ((0,i23),(i23,i24),(i24,i25))]
            if min(len(q) for q in segs)<15: continue
            pfs=[pf(q) for q in segs]
            if min(pfs)>1.15: cand.append((min(pfs),pfs[0],pfs[2],0,0,nm,sd,fn,sl,tp,off))
NR=int(os.environ.get('NR','10'))
cand.sort(key=lambda x:-x[0]); sel=[];seen=set()
for c_ in cand:
    k=(c_[5][:18],c_[6]); 
    if k in seen: continue
    seen.add(k); sel.append(c_)
    if len(sel)>=NR: break
if not sel: print(f'RES {SYMX} нет кандидатов (на обуч.+валид.)'); sys.exit()
TT=[]
for i,c_ in enumerate(sel):
    ei,xi,pr,kd=trd(*c_[5:]); TT.append(pd.DataFrame(dict(ei=ei,xi=xi,pr=pr,kd=kd,rule=i)))
A=pd.concat(TT).sort_values('ei').reset_index(drop=True)
def nonover(S,maxpos):
    keep=[];ends=[]
    for r in S.itertuples():
        ends=[e for e in ends if e>=r.ei]
        if len(ends)<maxpos: keep.append(r.Index);ends.append(r.xi)
    return S.loc[keep]
out=[]
for maxp in(3,):
    P=nonover(A,maxp)
    for lab,X,days in(('обуч',P[P.ei<i24],i24/24),('валид',P[(P.ei>=i24)&(P.ei<i25)],(i25-i24)/24),('ТЕСТ',P[P.ei>=i25],(n-i25)/24)):
        for adj in(0.05,):
            e=500;pkk=500;dd=0
            for p in X.pr.values: e*=1+0.05*10*(p-adj)/100; pkk=max(pkk,e); dd=max(dd,1-e/pkk)
            out.append((lab,len(X),len(X)/days,(X.kd==-1).sum(),100*(X.pr>0).mean() if len(X) else 0,pf((X.pr-adj).values) if len(X) else 0,e,dd))
print(f'RES {SYMX} правил={len(sel)} | '+' | '.join(f'{l}: {k}сд {d:.1f}/д ст{s} WR{w:.0f}% PF{p:.2f} ${e:,.0f} DD{dd*100:.0f}%' for l,k,d,s,w,p,e,dd in out)+f' | {time.time()-t0:.0f}с',flush=True)
pickle.dump((sel,P),open(f'full1h3_{SYMX}.pkl','wb'))
