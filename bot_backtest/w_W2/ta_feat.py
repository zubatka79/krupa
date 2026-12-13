import sys; sys.path.insert(0,"/home/claude/w_W2")
import numpy as np, pandas as pd
from btsim import *
from btdata import load_15m
mkt=Market(); raw=load_15m()
def ema(x,n): return pd.Series(x).ewm(span=n,adjust=False).mean().to_numpy()
def feats_for(sym):
    df=raw[sym]; ts=df["timestamp"].to_numpy(np.int64); i0=int(np.searchsorted(ts,START_MS)); sl=slice(i0,i0+N_BARS)
    # use extra history before START for warmup
    w0=max(0,i0-1200); sl2=slice(w0,i0+N_BARS); off=i0-w0
    o=df.open.to_numpy(float)[sl2];h=df.high.to_numpy(float)[sl2];l=df.low.to_numpy(float)[sl2];c=df.close.to_numpy(float)[sl2];v=df.volume.to_numpy(float)[sl2]; t=ts[sl2]
    S=pd.Series
    pc=np.r_[c[0],c[:-1]]; tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc))); atr=S(tr).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    F={}
    d=np.diff(c,prepend=c[0]); up=S(np.where(d>0,d,0)).ewm(alpha=1/14,adjust=False).mean(); dn=S(np.where(d<0,-d,0)).ewm(alpha=1/14,adjust=False).mean()
    F["rsi15"]=(100-100/(1+up/(dn+1e-12))).to_numpy()
    c1=S(c); up1=S(np.where(d>0,d,0)).ewm(alpha=1/56,adjust=False).mean(); dn1=S(np.where(d<0,-d,0)).ewm(alpha=1/56,adjust=False).mean()
    F["rsi1h"]=(100-100/(1+up1/(dn1+1e-12))).to_numpy()
    ll=S(l).rolling(14).min(); hh=S(h).rolling(14).max(); F["stochK"]=((c1-ll)/(hh-ll+1e-12)*100).to_numpy()
    m=ema(c,12)-ema(c,26); F["macd_h_atr"]=(m-ema(m,9))/atr
    tp=(h+l+c)/3; sma=S(tp).rolling(20).mean(); md=S(tp).rolling(20).apply(lambda x:np.mean(abs(x-x.mean())),raw=True)
    F["cci20"]=((S(tp)-sma)/(0.015*md+1e-12)).to_numpy()
    wl=S(h).rolling(14).max(); wlo=S(l).rolling(14).min(); F["willr"]=((wl-c1)/(wl-wlo+1e-12)*-100).to_numpy()
    tk=(S(h).rolling(36).max()+S(l).rolling(36).min())/2; kj=(S(h).rolling(104).max()+S(l).rolling(104).min())/2
    sa=((tk+kj)/2).shift(104); sb=((S(h).rolling(208).max()+S(l).rolling(208).min())/2).shift(104)
    top=np.maximum(sa,sb); bot=np.minimum(sa,sb)
    F["ich_cloud_atr"]=np.where(c>top,(c-top)/atr,np.where(c<bot,(c-bot)/atr,0.0))   # >0 above cloud
    F["ich_tk_kj_atr"]=((tk-kj)/atr).to_numpy()
    day=(t//86400000); dfd=pd.DataFrame({"day":day,"h":h,"l":l,"c":c,"tp":tp,"v":v})
    dd=dfd.groupby("day").agg(H=("h","max"),L=("l","min"),C=("c","last")); dd=dd.shift(1)
    P=(dd.H+dd.L+dd.C)/3; R1=2*P-dd.L; S1=2*P-dd.H
    mp=lambda s:dfd.day.map(s).to_numpy()
    Pv,R1v,S1v,Hy,Ly=mp(P),mp(R1),mp(S1),mp(dd.H),mp(dd.L)
    F["d_to_R1_atr"]=(R1v-c)/atr; F["d_to_S1_atr"]=(c-S1v)/atr; F["d_to_P_atr"]=(c-Pv)/atr
    F["d_to_yH_atr"]=(Hy-c)/atr; F["d_to_yL_atr"]=(c-Ly)/atr
    cv=(dfd.tp*dfd.v).groupby(dfd.day).cumsum(); cvv=dfd.v.groupby(dfd.day).cumsum(); vw=(cv/(cvv+1e-12)).to_numpy()
    F["vwap_atr"]=(c-vw)/atr
    e20=ema(c,20); atr10=S(tr).ewm(span=10,adjust=False).mean().to_numpy(); F["kelt"]=(c-e20)/(2*atr10)
    for n,nm in ((96,"96"),(288,"288")):
        hi=S(h).rolling(n).max().to_numpy(); lo=S(l).rolling(n).min().to_numpy(); F["don"+nm]=(c-lo)/(hi-lo+1e-12)
        F["d_hi"+nm+"_atr"]=(hi-c)/atr; F["d_lo"+nm+"_atr"]=(c-lo)/atr
    sg=np.sign(d); obv=np.cumsum(sg*v); F["obv_slope"]=(S(obv).diff(24)/ (S(v).rolling(96).sum()+1e-12)).to_numpy()
    mf=tp*v; pos=S(np.where(np.r_[0,np.diff(tp)]>0,mf,0)).rolling(14).sum(); neg=S(np.where(np.r_[0,np.diff(tp)]<0,mf,0)).rolling(14).sum(); F["mfi"]=(100-100/(1+pos/(neg+1e-12))).to_numpy()
    rng=h-l+1e-12; F["body_frac"]=(c-o)/rng; F["upwick"]=(h-np.maximum(o,c))/rng; F["lowwick"]=(np.minimum(o,c)-l)/rng
    hac=(o+h+l+c)/4; hao=np.zeros_like(c); hao[0]=o[0]
    for i in range(1,len(c)): hao[i]=(hao[i-1]+hac[i-1])/2
    hb=np.sign(hac-hao); st=np.zeros_like(c); 
    for i in range(1,len(c)): st[i]=(st[i-1]+hb[i]) if hb[i]==np.sign(st[i-1]) or st[i-1]==0 else hb[i]
    F["ha_streak"]=st
    F["ret1h_atr"]=(S(c).diff(4)/atr).to_numpy(); F["ret4h_atr"]=(S(c).diff(16)/atr).to_numpy(); F["ret24h_pct"]=(S(c).pct_change(96)*100).to_numpy()
    e50=ema(c,200); e200=ema(c,800); F["stack"]=(np.sign(e20-e50)+np.sign(e50-e200)); F["d_e200_atr"]=(c-e200)/atr
    pdm=S(np.maximum(h-np.r_[h[0],h[:-1]],0)); mdm=S(np.maximum(np.r_[l[0],l[:-1]]-l,0))
    pdm=np.where(pdm>mdm,pdm,0); mdm=np.where(mdm>pdm,mdm,0)
    F["di_diff"]=((S(pdm).ewm(alpha=1/14,adjust=False).mean()-S(mdm).ewm(alpha=1/14,adjust=False).mean())/atr).to_numpy()
    # market structure 1h: recent 20 bars high vs prior 20 bars high / low
    F["struct"]=np.sign(S(h).rolling(20).max()-S(h).rolling(20).max().shift(20))+np.sign(S(l).rolling(20).min()-S(l).rolling(20).min().shift(20))
    F["volspike"]=(S(v)/S(v).rolling(96).mean()).to_numpy()
    out=pd.DataFrame({k:np.asarray(x)[off:off+N_BARS] for k,x in F.items()})
    out["c"]=c[off:off+N_BARS]; return out
if __name__=="__main__":
    B=pd.read_pickle("candB.pkl"); B=B[B.final.isin(["LONG","SHORT"])].copy()
    btc=feats_for("BTCUSDT"); cache={}
    rows=[]
    for sym,gr in B.groupby("symbol"):
        f=feats_for(sym); cache[sym]=f
        x=f.iloc[gr.g.values].reset_index(drop=True); x.index=gr.index
        s=np.where(gr.final=="LONG",1,-1)
        out=pd.DataFrame(index=gr.index)
        sgn=lambda a:np.asarray(a)*s
        out["rsi15"]=np.where(s==1,x.rsi15,100-x.rsi15); out["rsi1h"]=np.where(s==1,x.rsi1h,100-x.rsi1h)
        out["stochK"]=np.where(s==1,x.stochK,100-x.stochK); out["mfi"]=np.where(s==1,x.mfi,100-x.mfi)
        out["willr"]=np.where(s==1,x.willr,-100-x.willr); out["cci20"]=sgn(x.cci20)
        for k in ["macd_h_atr","ich_cloud_atr","ich_tk_kj_atr","vwap_atr","kelt","obv_slope","body_frac","ha_streak","ret1h_atr","ret4h_atr","ret24h_pct","stack","d_e200_atr","di_diff","struct","d_to_P_atr"]:
            out[k]=sgn(x[k])
        out["don96"]=np.where(s==1,x.don96,1-x.don96); out["don288"]=np.where(s==1,x.don288,1-x.don288)
        out["room96_atr"]=np.where(s==1,x.d_hi96_atr,x.d_lo96_atr); out["room288_atr"]=np.where(s==1,x.d_hi288_atr,x.d_lo288_atr)
        out["room_pivot_atr"]=np.where(s==1,x.d_to_R1_atr*-1*-1,x.d_to_S1_atr)  # long: room up to R1; short: room down to S1
        out["room_yday_atr"]=np.where(s==1,x.d_to_yH_atr,x.d_to_yL_atr)
        out["wick_against"]=np.where(s==1,x.upwick,x.lowwick); out["wick_with"]=np.where(s==1,x.lowwick,x.upwick)
        out["volspike"]=x.volspike.values
        bt=btc.iloc[gr.g.values].reset_index(drop=True); bt.index=gr.index
        out["rs4h_vs_btc"]=sgn(x.ret4h_atr.values*0+ (pd.Series(f.c).pct_change(16).iloc[gr.g.values].values - pd.Series(btc.c).pct_change(16).iloc[gr.g.values].values)*100)
        out["btc_ret4h_atr"]=sgn(bt.ret4h_atr.values); out["btc_rsi1h"]=np.where(s==1,bt.rsi1h,100-bt.rsi1h)
        rows.append(out)
    X=pd.concat(rows).sort_index(); X=B[["symbol","final","key","g"]].join(X)
    X.to_pickle("ta_feats_B.pkl"); print(X.shape, X.isna().mean().round(3).sort_values().tail(5).to_dict())
