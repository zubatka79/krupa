import numpy as np,pandas as pd,ctypes
P=ctypes.POINTER; D=lambda a:a.ctypes.data_as(P(ctypes.c_double))
lib=ctypes.CDLL('/home/claude/naked/nk.so')
lib.run.argtypes=[ctypes.c_int]+[P(ctypes.c_double)]*4+[P(ctypes.c_byte),ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*3+[ctypes.c_int]*2+[P(ctypes.c_int),P(ctypes.c_int),P(ctypes.c_byte),P(ctypes.c_double),P(ctypes.c_byte),ctypes.c_int]
def load(sym):
    import os
    p=f'/home/claude/full/c/data_12m/{sym}_15m.npz'
    z=np.load(p if os.path.exists(p) else f'/home/claude/full/c_extra/{sym}_15m.npz')
    d=pd.DataFrame({k:z[k] for k in('timestamp','open','high','low','close','volume')})
    if os.environ.get('TF')=='1h':  # TF1H
        g=d.timestamp.values//3600000
        d=d.groupby(g).agg(timestamp=('timestamp','first'),open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'),volume=('volume','sum')).reset_index(drop=True)
        d['timestamp']=(d.timestamp//3600000)*3600000
    return d
def trades(df_arr,sig,a,b,sl,tp,trd=0.005,maxhold=288,cool=0):
    o,h,l,c=df_arr; n=len(o); M=20000
    ei=np.zeros(M,np.int32);xi=np.zeros(M,np.int32);sd=np.zeros(M,np.int8);pr=np.zeros(M);kd=np.zeros(M,np.int8)
    sg=np.ascontiguousarray(sig,dtype=np.int8)
    k=lib.run(n,D(o),D(h),D(l),D(c),sg.ctypes.data_as(P(ctypes.c_byte)),a,b,sl,tp,trd,maxhold,cool,ei.ctypes.data_as(P(ctypes.c_int)),xi.ctypes.data_as(P(ctypes.c_int)),sd.ctypes.data_as(P(ctypes.c_byte)),pr.ctypes.data_as(P(ctypes.c_double)),kd.ctypes.data_as(P(ctypes.c_byte)),M)
    return ei[:k].copy(),xi[:k].copy(),sd[:k].copy(),pr[:k].copy(),kd[:k].copy()
NOTIONAL=7500.0   # 15% от $5000 x 10 плечо, без реинвеста
def stats(ei,pr,kd,mask=None):
    if mask is not None: ei,pr,kd=ei[mask],pr[mask],kd[mask]
    n=len(pr)
    if n==0: return dict(n=0,pnl=0,st=0,wr=0,dd=0,pf=0)
    usd=pr/100*NOTIONAL; eq=np.cumsum(usd); dd=(np.maximum.accumulate(np.r_[0,eq])[1:]-eq).max()
    gw=usd[usd>0].sum();gl=-usd[usd<=0].sum()
    return dict(n=n,pnl=usd.sum(),st=int((kd==-1).sum()),wr=100*(pr>0).mean(),dd=dd,pf=gw/max(gl,1e-9))
lib2=ctypes.CDLL('/home/claude/naked/nk2.so')
lib2.run2.argtypes=[ctypes.c_int]+[P(ctypes.c_double)]*4+[P(ctypes.c_byte),ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*3+[ctypes.c_int]*2+[ctypes.c_double,ctypes.c_int,ctypes.c_double,ctypes.c_double]+[P(ctypes.c_int),P(ctypes.c_int),P(ctypes.c_byte),P(ctypes.c_double),P(ctypes.c_byte),ctypes.c_int]
def trades2(arr,sig,a,b,sl,tp,trd=0.005,maxhold=288,cool=2,off=-1.0,wait=8,be_t=0.0,be_l=0.0):
    o,h,l,c=arr; n=len(o); M=20000
    ei=np.zeros(M,np.int32);xi=np.zeros(M,np.int32);sd=np.zeros(M,np.int8);pr=np.zeros(M);kd=np.zeros(M,np.int8)
    sg=np.ascontiguousarray(sig,dtype=np.int8)
    k=lib2.run2(n,D(o),D(h),D(l),D(c),sg.ctypes.data_as(P(ctypes.c_byte)),a,b,sl,tp,trd,maxhold,cool,off,wait,be_t,be_l,ei.ctypes.data_as(P(ctypes.c_int)),xi.ctypes.data_as(P(ctypes.c_int)),sd.ctypes.data_as(P(ctypes.c_byte)),pr.ctypes.data_as(P(ctypes.c_double)),kd.ctypes.data_as(P(ctypes.c_byte)),M)
    return ei[:k].copy(),xi[:k].copy(),sd[:k].copy(),pr[:k].copy(),kd[:k].copy()
lib3=ctypes.CDLL('/home/claude/naked/nk3.so')
lib3.run3.argtypes=[ctypes.c_int]+[P(ctypes.c_double)]*4+[P(ctypes.c_byte),ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*3+[ctypes.c_int]*2+[ctypes.c_double,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double]+[P(ctypes.c_int),P(ctypes.c_int),P(ctypes.c_byte),P(ctypes.c_double),P(ctypes.c_byte),ctypes.c_int]
def trades3(arr,sig,a,b,sl,tp,trd=0.005,maxhold=144,cool=1,off=-1.0,wait=8,be_t=0.0,be_l=0.0,pen=0.0003):
    o,h,l,c=arr; n=len(o); M=20000
    ei=np.zeros(M,np.int32);xi=np.zeros(M,np.int32);sd=np.zeros(M,np.int8);pr=np.zeros(M);kd=np.zeros(M,np.int8)
    sg=np.ascontiguousarray(sig,dtype=np.int8)
    k=lib3.run3(n,D(o),D(h),D(l),D(c),sg.ctypes.data_as(P(ctypes.c_byte)),a,b,sl,tp,trd,maxhold,cool,off,wait,be_t,be_l,pen,ei.ctypes.data_as(P(ctypes.c_int)),xi.ctypes.data_as(P(ctypes.c_int)),sd.ctypes.data_as(P(ctypes.c_byte)),pr.ctypes.data_as(P(ctypes.c_double)),kd.ctypes.data_as(P(ctypes.c_byte)),M)
    return ei[:k].copy(),xi[:k].copy(),sd[:k].copy(),pr[:k].copy(),kd[:k].copy()
lib4=ctypes.CDLL('/home/claude/naked/nk4.so')
lib4.run4.argtypes=[ctypes.c_int]+[P(ctypes.c_double)]*4+[P(ctypes.c_byte),ctypes.c_int,ctypes.c_int]+[ctypes.c_double]*3+[ctypes.c_int]*2+[ctypes.c_double,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double]+[P(ctypes.c_int),P(ctypes.c_int),P(ctypes.c_byte),P(ctypes.c_double),P(ctypes.c_byte),ctypes.c_int]
def trades4(arr,sig,a,b,sl,tp,trd=0.005,maxhold=144,cool=1,off=-1.0,wait=8,be_t=0.0,be_l=0.0,pen=0.0003,tpen=0.0002):
    o,h,l,c=arr; n=len(o); M=20000
    ei=np.zeros(M,np.int32);xi=np.zeros(M,np.int32);sd=np.zeros(M,np.int8);pr=np.zeros(M);kd=np.zeros(M,np.int8)
    sg=np.ascontiguousarray(sig,dtype=np.int8)
    k=lib4.run4(n,D(o),D(h),D(l),D(c),sg.ctypes.data_as(P(ctypes.c_byte)),a,b,sl,tp,trd,maxhold,cool,off,wait,be_t,be_l,pen,tpen,ei.ctypes.data_as(P(ctypes.c_int)),xi.ctypes.data_as(P(ctypes.c_int)),sd.ctypes.data_as(P(ctypes.c_byte)),pr.ctypes.data_as(P(ctypes.c_double)),kd.ctypes.data_as(P(ctypes.c_byte)),M)
    return ei[:k].copy(),xi[:k].copy(),sd[:k].copy(),pr[:k].copy(),kd[:k].copy()
