import sys,pickle
SYMX=sys.argv[1]
exec(open('aud.py').read().split("T=[]\nfor k,c_")[0])
uniq=[];seen=[]
for c_ in sel:
    key=tuple(run(c_).ei.values[:50])
    if key in seen: continue
    seen.append(key); uniq.append(c_)
rules=[]
for c_ in uniq:
    nm=c_[5]
    if SYMX=='GALAUSDT' and nm in('Дончиан55 ложный пробой','BB2.5 пробой','Боллинджер 2.5: пробой'): c_=c_[:8]+(0.03,)+c_[9:]
    if SYMX=='XMRUSDT' and nm in('EMAкрест 20/50','EMA 20/50 кросс'): continue
    rules.append(c_)
def run2(c_,mode):
    nm,sd,fn,sl,tp,of=c_[5:]; sgn=1 if sd=='LONG' else -1; fl,fs=FL[fn]
    sig=np.where(np.nan_to_num(ALL[(nm,sd)]).astype(bool)&(fl if sgn==1 else fs),sgn,0).astype(np.int8)
    kind,a,b=mode; tp_=tp; trd=0.005; be=(0,0)
    if kind=='be': be=(a*tp,b*tp)
    if kind=='trail': tp_=-a*tp; trd=b
    ei,xi,_,pr,kd=trades4(arr,sig,800,n,sl,tp_,trd,96,1,of,4,be[0],be[1])
    return pd.DataFrame(dict(ei=ei,xi=xi,pr=pr-0.05,kd=kd,t=ts[ei],tx=ts[xi],coin=SYMX))
MODES=[('base',0,0)]+[('be',a,b) for a,b in((0.5,0.1),(0.7,0.15),(0.5,0.25))]+[('trail',a,b) for a in(0.7,1.0) for b in(0.004,0.007,0.01)]
out={m:pd.concat([run2(c_,m) for c_ in rules]) for m in MODES}
pickle.dump(out,open(f'exit_{SYMX}.pkl','wb')); print(SYMX,'ok')
