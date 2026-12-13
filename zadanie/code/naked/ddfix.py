import pickle,pandas as pd,numpy as np
G=pickle.load(open('exit_GALAUSDT.pkl','rb'))[('base',0,0)];X=pickle.load(open('exit_XMRUSDT.pkl','rb'))[('base',0,0)]
G['side']=np.sign(G.pr*0+1); 
A=pd.concat([G,X]).sort_values('t').reset_index(drop=True)
# сторону восстановим: у GALA все шорты; у XMR из правил — возьмём по знаку движения не можем, поэтому храним отдельно
def pf(x): g=x[x>0].sum();l=-x[x<=0].sum(); return g/max(l,1e-9)
T25=pd.Timestamp('2025-01-01').value//10**6; H=3600000
def sim(A,maxpos=3,per_coin=3,stop_pause=(0,0,0),coin_cd=0,day_lim=0,mg=0.05):
    keep=[];open_=[];stops=[];pause=-1;cd={};e=500;pk=500;dd=0;day=None;dayloss=0;trades=[]
    for r in A.itertuples():
        open_=[x for x in open_ if x[0]>=r.t]
        if r.t<pause: continue
        if cd.get(r.coin,-1)>r.t: continue
        if len(open_)>=maxpos or sum(1 for x in open_ if x[1]==r.coin)>=per_coin: continue
        d=r.t//86400000
        if d!=day: day=d; dayloss=0
        if day_lim and dayloss<=-day_lim: continue
        open_.append((r.tx,r.coin)); trades.append(r)
        if r.kd==-1:
            if coin_cd: cd[r.coin]=r.tx+coin_cd*H
            stops.append(r.tx); n,win,ph=stop_pause
            if n and len([s for s in stops if s>r.tx-win*H])>=n: pause=r.tx+ph*H
        dayloss+=0.05*10*r.pr if False else mg*10*r.pr
    return pd.DataFrame(trades)
def rep(P,mg=0.05):
    out=[]
    for m in(P.t<T25,P.t>=T25):
        Y=P[m]; e=500;pk=500;dd=0
        for p in Y.pr.values: e*=1+mg*10*p/100; pk=max(pk,e); dd=max(dd,1-e/pk)
        out.append(f'{len(Y)}сд ст{(Y.kd==-1).sum()} PF{pf(Y.pr.values):.2f} ${e:,.0f} DD{dd*100:.0f}%')
    return ' | '.join(out)
V={'как сейчас (до 3 позиций)':{},
 'до 2 позиций':dict(maxpos=2),'1 позиция':dict(maxpos=1),
 '1 позиция на монету':dict(per_coin=1),
 'пауза монеты 24ч после стопа':dict(coin_cd=24),'пауза монеты 72ч после стопа':dict(coin_cd=72),
 '2 стопа за 24ч → пауза 24ч':dict(stop_pause=(2,24,24)),'3 стопа за 48ч → пауза 48ч':dict(stop_pause=(3,48,48)),
 'дневной стоп -5%':dict(day_lim=5),
 '1 на монету + пауза монеты 24ч':dict(per_coin=1,coin_cd=24)}
print('вариант | ОБУЧЕНИЕ 2022–24 | ПРОВЕРКА 2025–26  (маржа 5%)')
for k,v in V.items(): print(f'{k:34s} | '+rep(sim(A,**v)))
print('\nДоп. варианты:')
for k,v in {'пауза монеты 12ч':dict(coin_cd=12),'пауза монеты 36ч':dict(coin_cd=36),'пауза монеты 48ч':dict(coin_cd=48),
 'пауза монеты 24ч + 3 стопа/48ч → пауза 48ч':dict(coin_cd=24,stop_pause=(3,48,48)),
 'пауза монеты 24ч + дневной стоп -5%':dict(coin_cd=24,day_lim=5),
 'пауза монеты 24ч + до 2 позиций':dict(coin_cd=24,maxpos=2)}.items(): print(f'{k:44s} | '+rep(sim(A,**v)))
P=sim(A,coin_cd=24); Y=P[P.t>=pd.Timestamp('2026-01-01').value//10**6].copy()
for mg in(0.05,0.08,0.10):
    e=500;pk=500;dd=0
    for p in Y.pr.values: e*=1+mg*10*p/100; pk=max(pk,e); dd=max(dd,1-e/pk)
    print(f'2026 с паузой 24ч, маржа {int(mg*100)}%: сделок {len(Y)} ({len(Y)/335:.1f}/д) стопов {(Y.kd==-1).sum()} винрейт {100*(Y.pr>0).mean():.0f}% PF {pf(Y.pr.values):.2f} $500→${e:,.0f} просадка {dd*100:.0f}%')
