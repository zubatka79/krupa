import sys
SYMX=sys.argv[1]; sys.argv=['x',SYMX]
exec(open('/home/claude/naked/prep.py').read())
import pickle,time,tv,tv2,div,pat
V=df.volume.values.astype(float)
ALL=dict(base); ALL.update(tv.tv_signals(o,h,l,c,V)); ALL.update(tv2.tv2(o,h,l,c,V)); ALL.update(div.divs(o,h,l,c,V)); ALL.update(pat.patterns(o,h,l,c))
pickle.dump(ALL,open(f'ALL_{SYMX}.pkl','wb'))
EX=[(sl,tp,off) for sl in(0.02,0.03) for tp in(0.015,0.02,0.03) for off in(-1,0.003)]
res=[]
for (nm,sd),m in ALL.items():
    sgn=1 if sd=='LONG' else -1; m=np.nan_to_num(m).astype(bool)
    for fn,(fl,fs) in FL.items():
        mm=m&(fl if sgn==1 else fs)
        if mm.sum()<150: continue
        sig=np.where(mm,sgn,0).astype(np.int8)
        for sl,tp,off in EX:
            ei,xi,_,pr,kd=trades4(arr,sig,800,n,sl,tp,0.005,192,1,off,8,0.0,0.0)
            if len(pr)<150: continue
            mt=ei<T_SPLIT; a1=stats(ei,pr,kd,mt); a2=stats(ei,pr,kd,~mt)
            res.append((nm,sd,fn,sl,tp,off,a1['n'],a1['pnl'],a1['st'],a1['wr'],a1['pf'],a2['n'],a2['pnl'],a2['st'],a2['wr'],a2['pf']))
R=pd.DataFrame(res,columns='name side flt sl tp off trn trp trs trw trpf bn bp bs bw bpf'.split()); R.to_pickle(f'Rs_{SYMX}.pkl')
# оценка "послушности": правила выбраны ТОЛЬКО по обучению, смотрим слепой
C=R[(R.trn>=200)&(R.trp>0)&(R.trpf>1.12)].sort_values('trpf',ascending=False).drop_duplicates(['name','side']).head(12)
days=(n-T_SPLIT)/96
if len(C)==0: print(f'{SYMX} нет кандидатов'); sys.exit()
w=(C.bn*C.bpf).sum()/C.bn.sum()
pnl=C.bp.sum(); frac=(C.bp>0).mean(); wr=(C.bw*C.bn).sum()/C.bn.sum(); nn=C.bn.sum(); st=C.bs.sum()
print(f'RESULT {SYMX} баров={n} кандидатов={len(C)} доля_плюс_на_слепом={frac:.2f} PF_слеп_средний={w:.2f} WR_слеп={wr:.0f}% сделок/день_на_правило={C.bn.mean()/days:.2f} прибыль_слеп_$7500={pnl:.0f} дневной_размах={100*np.mean([(h[i*96:(i+1)*96].max()-l[i*96:(i+1)*96].min())/c[i*96] for i in range(n//96)]):.1f}')
