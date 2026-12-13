import numpy as np,pandas as pd
S_=pd.Series
def ema_(x,n): return S_(x).ewm(span=n,adjust=False).mean().to_numpy()
def tv_signals(o,h,l,c,v):
    n=len(c); S={}
    def add(nm,lg,sh): S[(nm,'LONG')]=np.nan_to_num(lg).astype(bool); S[(nm,'SHORT')]=np.nan_to_num(sh).astype(bool)
    tr=np.maximum(h-l,np.maximum(abs(h-np.r_[c[0],c[:-1]]),abs(l-np.r_[c[0],c[:-1]])))
    # 1 Squeeze Momentum (LazyBear)
    for kcm in(1.5,):
        ma=S_(c).rolling(20).mean(); sd=S_(c).rolling(20).std(); bbu,bbl=ma+2*sd,ma-2*sd
        rma=S_(tr).rolling(20).mean(); kcu,kcl=ma+kcm*rma,ma-kcm*rma
        sqz=(bbl>kcl)&(bbu<kcu); rel=(~sqz)&sqz.shift(1,fill_value=False)
        src=c-((S_(h).rolling(20).max()+S_(l).rolling(20).min())/2+ma)/2
        x=np.arange(20)-9.5; den=(x**2).sum()
        slope=src.rolling(20).apply(lambda y:(x*(y-y.mean())).sum()/den,raw=True); mom=(src.rolling(20).mean()+slope*9.5).to_numpy()
        mom=np.nan_to_num(mom); up=mom>np.roll(mom,1)
        add('Squeeze Momentum: выход из сжатия',rel.to_numpy()&(mom>0),rel.to_numpy()&(mom<0))
        add('Squeeze Momentum: гистограмма меняет знак',(mom>0)&(np.roll(mom,1)<=0),(mom<0)&(np.roll(mom,1)>=0))
        sq=sqz.to_numpy(); add('Squeeze Momentum: сжатие и рост импульса',sq&(mom<0)&up,sq&(mom>0)&~up)
    # 2 UT Bot (ATR trailing stop)
    for a_,per in((1.0,10),(2.0,10),(3.0,14)):
        atr=S_(tr).ewm(alpha=1/per,adjust=False).mean().to_numpy(); nl=a_*atr; ts=np.zeros(n); ts[0]=c[0]
        for i in range(1,n):
            p=ts[i-1]
            if c[i]>p and c[i-1]>p: ts[i]=max(p,c[i]-nl[i])
            elif c[i]<p and c[i-1]<p: ts[i]=min(p,c[i]+nl[i])
            else: ts[i]=c[i]-nl[i] if c[i]>p else c[i]+nl[i]
        lg=(c>ts)&(np.roll(c,1)<=np.roll(ts,1)); sh=(c<ts)&(np.roll(c,1)>=np.roll(ts,1)); add(f'UT Bot ключ {a_} ATR{per}',lg,sh)
    # 3 WaveTrend (LazyBear)
    ap=(h+l+c)/3; esa=ema_(ap,10); d=ema_(abs(ap-esa),10); ci=(ap-esa)/(0.015*d+1e-12); wt1=ema_(ci,21); wt2=S_(wt1).rolling(4).mean().to_numpy()
    for ob in(53,60):
        add(f'WaveTrend кросс в зоне ±{ob}',(wt1>wt2)&(np.roll(wt1,1)<=np.roll(wt2,1))&(wt1<-ob),(wt1<wt2)&(np.roll(wt1,1)>=np.roll(wt2,1))&(wt1>ob))
    # 4 Структура рынка: свинги k баров, BOS/CHoCH
    for k in(3,6):
        H=S_(h);L=S_(l); ph=(H==H.rolling(2*k+1,center=True).max()).to_numpy(); pl=(L==L.rolling(2*k+1,center=True).min()).to_numpy()
        lastH=np.nan;lastL=np.nan;trend=0;bos_l=np.zeros(n,bool);bos_s=np.zeros(n,bool);ch_l=np.zeros(n,bool);ch_s=np.zeros(n,bool)
        for i in range(n):
            j=i-k   # свинг подтверждён через k баров
            if j>=0:
                if ph[j]: lastH=h[j]
                if pl[j]: lastL=l[j]
            if lastH==lastH and c[i]>lastH and (i==0 or c[i-1]<=lastH):
                if trend<=0: ch_l[i]=True
                else: bos_l[i]=True
                trend=1
            if lastL==lastL and c[i]<lastL and (i==0 or c[i-1]>=lastL):
                if trend>=0: ch_s[i]=True
                else: bos_s[i]=True
                trend=-1
        add(f'Структура: BOS (свинг {k})',bos_l,bos_s); add(f'Структура: CHoCH разворот (свинг {k})',ch_l,ch_s)
    # 5 FVG: возврат в разрыв
    gl_hi=np.nan;gl_lo=np.nan;gs_hi=np.nan;gs_lo=np.nan;age_l=age_s=999;f_l=np.zeros(n,bool);f_s=np.zeros(n,bool)
    for i in range(2,n):
        if l[i]>h[i-2] and (l[i]-h[i-2])/c[i]>0.0015: gl_lo,gl_hi,age_l=h[i-2],l[i],0
        if h[i]<l[i-2] and (l[i-2]-h[i])/c[i]>0.0015: gs_hi,gs_lo,age_s=l[i-2],h[i],0
        age_l+=1;age_s+=1
        if gl_lo==gl_lo and 2<=age_l<=96 and l[i]<=gl_hi and c[i]>gl_lo and c[i]>o[i]: f_l[i]=True; gl_lo=np.nan
        if gs_hi==gs_hi and 2<=age_s<=96 and h[i]>=gs_lo and c[i]<gs_hi and c[i]<o[i]: f_s[i]=True; gs_hi=np.nan
    add('FVG: возврат в разрыв',f_l,f_s)
    # 6 Order block: последняя встречная свеча перед импульсом, ретест
    atr14=S_(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy(); ob_l=np.zeros(n,bool);ob_s=np.zeros(n,bool); zl=None;zs=None
    for i in range(4,n):
        if c[i]-o[i-2]>2.0*atr14[i] and c[i]>h[i-1] :
            for q in range(i-3,max(i-9,0),-1):
                if c[q]<o[q]: zl=(l[q],max(o[q],c[q]),i); break
        if o[i-2]-c[i]>2.0*atr14[i] and c[i]<l[i-1]:
            for q in range(i-3,max(i-9,0),-1):
                if c[q]>o[q]: zs=(min(o[q],c[q]),h[q],i); break
        if zl and i-zl[2]>3 and i-zl[2]<192:
            if l[i]<=zl[1] and c[i]>zl[0] and c[i]>o[i]: ob_l[i]=True; zl=None
            elif c[i]<zl[0]: zl=None
        if zs and i-zs[2]>3 and i-zs[2]<192:
            if h[i]>=zs[0] and c[i]<zs[1] and c[i]<o[i]: ob_s[i]=True; zs=None
            elif c[i]>zs[1]: zs=None
    add('Order Block: ретест',ob_l,ob_s)
    # 7 Volume Profile (288 баров): VAL/VAH отбой
    W=288;bins=40;val=np.full(n,np.nan);vah=np.full(n,np.nan);poc=np.full(n,np.nan)
    for i in range(W,n,4):
        cc=c[i-W:i];vv=v[i-W:i];lo,hi=cc.min(),cc.max()
        if hi<=lo: continue
        hist,edges=np.histogram(cc,bins=bins,range=(lo,hi),weights=vv); k=hist.argmax(); poc[i:i+4]=(edges[k]+edges[k+1])/2
        tot=hist.sum();a=b=k;acc=hist[k]
        while acc<0.7*tot and (a>0 or b<bins-1):
            ua=hist[a-1] if a>0 else -1; ub=hist[b+1] if b<bins-1 else -1
            if ua>=ub: a-=1;acc+=hist[a]
            else: b+=1;acc+=hist[b]
        val[i:i+4]=edges[a];vah[i:i+4]=edges[b+1]
    add('Volume Profile: отбой от границы зоны стоимости',(l<=val*1.001)&(c>val)&(c>o),(h>=vah*0.999)&(c<vah)&(c<o))
    add('Volume Profile: возврат к POC после выхода',(np.roll(c,1)<val)&(c>val),(np.roll(c,1)>vah)&(c<vah))
    # 8 Nadaraya-Watson (каузальный) с полосой
    for hb in(8,):
        wk=np.exp(-(np.arange(100)**2)/(2*hb*hb)); wk/=wk.sum(); yh=np.convolve(c,wk)[:n]
        mae=S_(abs(c-yh)).rolling(100).mean().to_numpy()
        for m_ in(2.0,2.5):
            up=yh+m_*mae;dn=yh-m_*mae; add(f'Nadaraya-Watson полоса ×{m_}: возврат',(np.roll(c,1)<np.roll(dn,1))&(c>dn),(np.roll(c,1)>np.roll(up,1))&(c<up))
    # 9 Heikin Ashi разворот после серии
    hc=(o+h+l+c)/4; ho=np.zeros(n);ho[0]=o[0]
    for i in range(1,n): ho[i]=(ho[i-1]+hc[i-1])/2
    gr=hc>ho; add('Heikin Ashi: смена цвета после 4+ свечей',(gr)&(S_((~gr).astype(int)).rolling(4).sum().shift(1).to_numpy()==4),(~gr)&(S_(gr.astype(int)).rolling(4).sum().shift(1).to_numpy()==4))
    return S
