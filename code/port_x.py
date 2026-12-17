import os
import json
src=open('search.py').read().split('if __name__')[0]; exec(src)
picks=[json.loads(l) for l in open(__import__('os').environ.get('PICKS','picks.jsonl'))]
_t0,N15,_=_load('BTCUSDT')
TR=[]  # (entry15, exit15, ret, sym, side, name)
C15={}
for r in picks:
    k=4 if r.get('tf')=='60m' else 1
    globals()['TFK']=k; globals()['MODE']=r.get('mode','single')
    s=1 if r['side']=='LONG' else -1
    t0,n,B=load(r['sym']); _,_,BT=load('BTCUSDT'); F=features(B,BT['close'])
    c,o,h,l=B['close'],B['open'],B['high'],B['low']
    idx=np.nonzero(get_trig(F,c,o,h,l,s)[r['trig']]&get_filt(F,c,s)[r['filt']])[0].astype(np.int32)
    xf=r.get('xfilt')
    if xf:
        hr=(np.arange(n)*k//4)%24; br=np.nan_to_num(F['btc_r4'])
        m=np.ones(n,bool)
        if xf=='btc_calm': m=np.abs(br)<0.007
        if xf=='no_us': m=~((hr>=13)&(hr<=16))
        idx=idx[m[idx]]
    ret=np.empty(n); exi=np.empty(n,np.int32); mae=np.empty(n)
    L.exits(n,dp(o),dp(h),dp(l),dp(c),s,r['sl'],r['tp'],r['be'][0],r['be'][1],r['trail'][0],r['trail'][1],MAXH//k,SLIP,TK,MK,dp(ret),ip(exi),dp(mae))
    nm=f"{r['sym'][:-4]} {r['side']} {15*k}m {r['trig']}"
    _,_,B15=_load(r['sym']); C15[nm]=(B15['close'],B15['high'],B15['low'],s)
    TR.append((nm,[(k*i+k-1,k*int(exi[i])+k-1,float(ret[i])) for i in idx if exi[i]>=0 and not np.isnan(ret[i])]))
def sim(a,b,maxpos=5,mpct=float(os.environ.get('MP','0.15')),lev=10):
    ev={}
    for nm,lst in TR:
        for e,x,rr in lst:
            if a<=e<b and x<b: ev.setdefault(e,[]).append((nm,x,rr))
    eq=500.0; peak=500.0; dd=0.0; openp={}; busy={}; st={}
    for g in range(a,b):
        # close exits at g
        for nm in [k for k,v in openp.items() if v[1]==g]:
            m,x,rr,e,px=openp.pop(nm); eq+=m*lev*rr; s_=st.setdefault(nm,[0,0,0,0.0]); s_[0]+=1; s_[1]+=rr>0; s_[2]+=rr<-0.01; s_[3]+=m*lev*rr
        if g in ev:
            for nm,x,rr in ev[g]:
                if nm in openp or busy.get(nm,-1)>=g or len(openp)>=maxpos: continue
                if any(k.split()[0]==nm.split()[0] for k in openp): continue
                if sum(v[0] for v in openp.values())+eq*mpct>eq*0.85: continue
                cl=C15[nm][0]; openp[nm]=(eq*mpct,x,rr,g,cl[g]); busy[nm]=x
        # mark-to-market (worst of bar)
        u=0.0
        for nm,(m,x,rr,e,px) in openp.items():
            cl,hi,lo,s=C15[nm]
            w=lo[g] if s>0 else hi[g]
            if w==w: u+=m*lev*(s*(w-px)/px)
        cur=eq+u
        if cur<peak: dd=min(dd,(cur-peak)/peak)
        if eq>peak: peak=eq
    nt=sum(v[0] for v in st.values()); nw=sum(v[1] for v in st.values()); ns=sum(v[2] for v in st.values())
    return dict(n=nt,stops=ns,wr=round(100*nw/max(nt,1),1),dd=round(100*dd,1),usd=round(eq)),st
yb={y:int((pd.Timestamp(d,tz='UTC').value//10**6-_t0)//M15) for y,d in YEARS.items()}
for y in YEARS:
    a=yb[y]; b=yb.get(y+1,N15)
    m,st=sim(a,b); print('Y',y,json.dumps(m))
    for nm,v in st.items(): print('   ',nm,v[0],v[2],round(100*v[1]/v[0],1),round(v[3]))
m,st=sim(yb[2022],N15); print('ALL',json.dumps(m))
