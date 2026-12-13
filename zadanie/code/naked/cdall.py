import sys
SYMX=sys.argv[1]
exec(open('aud.py').read().split("T=[]\nfor k,c_")[0])
A=pd.concat([run(c_).assign(rule=k) for k,c_ in enumerate(sel)]).sort_values('ei').reset_index(drop=True)
A['t']=ts[A.ei.values];A['tx']=ts[A.xi.values]
A=A.drop_duplicates(['ei','side','pr'])
A.assign(coin=SYMX).to_pickle(f'cdA_{SYMX}.pkl')
def sim(A,cd_h):
    out=[];open_=[];cd=-1
    for r in A.itertuples():
        open_=[x for x in open_ if x>=r.t]
        if r.t<cd or len(open_)>=3: continue
        open_.append(r.tx); out.append(r)
        if r.kd==-1 and cd_h: cd=r.tx+cd_h*3600000
    return pd.DataFrame(out)
T25=pd.Timestamp('2025-01-01').value//10**6
res=[]
for cd_h in(0,24):
    P=sim(A,cd_h)
    for m in(P.t<T25,P.t>=T25):
        Y=P[m]; e=500;pk=500;dd=0
        for p in Y.pr.values: e*=1+0.05*10*p/100; pk=max(pk,e); dd=max(dd,1-e/pk)
        res.append(f'{len(Y)/(1096 if (Y.t<T25).all() else 700):.1f}/д ст{(Y.kd==-1).sum()} PF{pf(Y.pr.values):.2f} ${e:,.0f} DD{dd*100:.0f}%')
print(f'CD {SYMX:13s} без паузы: обуч {res[0]} | пров {res[1]} || пауза 24ч: обуч {res[2]} | пров {res[3]}',flush=True)
