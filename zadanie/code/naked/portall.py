import pandas as pd,numpy as np,glob
def pf(x): g=x[x>0].sum();l=-x[x<=0].sum(); return g/max(l,1e-9)
D={f.split('_')[1].split('.')[0]:pd.read_pickle(f) for f in glob.glob('cdA_*.pkl')}
T25=pd.Timestamp('2025-01-01').value//10**6; T26=pd.Timestamp('2026-01-01').value//10**6
def port(coins,maxpos=6,per_coin=3,cd_h=24):
    A=pd.concat([D[c] for c in coins]).sort_values('t'); out=[];open_=[];cd={}
    for r in A.itertuples():
        open_=[x for x in open_ if x[0]>=r.t]
        if cd.get(r.coin,-1)>r.t or len(open_)>=maxpos or sum(1 for x in open_ if x[1]==r.coin)>=per_coin: continue
        open_.append((r.tx,r.coin)); out.append(r)
        if r.kd==-1: cd[r.coin]=r.tx+cd_h*3600000
    return pd.DataFrame(out)
def rep(lab,P,mg=0.05):
    for per,m,days in(('обучение 2022–24',P.t<T25,1096),('проверка 2025–26',P.t>=T25,700),('2026 год',P.t>=T26,335)):
        Y=P[m]; e=500;pk=500;dd=0
        for p in Y.pr.values: e*=1+mg*10*p/100; pk=max(pk,e); dd=max(dd,1-e/pk)
        print(f'{lab:30s} {per:17s} сделок {len(Y):5d} ({len(Y)/days:.1f}/д) стопов {(Y.kd==-1).sum():4d} WR {100*(Y.pr>0).mean():.0f}% PF {pf(Y.pr.values):.2f} $500→${e:,.0f} просадка {dd*100:.0f}%')
allc=sorted(D); rep('ВСЕ 36 монет (без отбора)',port(allc,maxpos=6))
# честный отбор: только по обучению — монеты с PF на обучении (с паузой) выше медианы
tr={}
for c in allc:
    P=port([c]); Y=P[P.t<T25]; tr[c]=pf(Y.pr.values)
top=[c for c in allc if tr[c]>=np.median(list(tr.values()))]
print('отбор по обучению:',top); rep('Отбор по обучению',port(top,maxpos=6))
best=['GALAUSDT','1000PEPEUSDT','MNTUSDT','ARBUSDT','APTUSDT','AVAXUSDT','ETCUSDT','XMRUSDT','SUIUSDT']
rep('9 лучших по проверке',port(best,maxpos=6))
for mp in(4,8): rep(f'ВСЕ 36, до {mp} позиций',port(allc,maxpos=mp))
