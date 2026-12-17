#include <math.h>
/* exits for entries at every bar i (entry at close of bar i). side=+1 long,-1 short. outputs: ret (net price return incl fees+slip), ex (exit bar), mae (worst price return during hold, >= -1) */
void exits(int n,const double*o,const double*h,const double*l,const double*c,int side,
  double sl,double tp,double bet,double bel,double trt,double trd,int maxh,double slip,double tk,double mk,
  double*ret,int*ex,double*mae){
  for(int i=0;i<n;i++){
    ret[i]=NAN;ex[i]=-1;mae[i]=0;
    if(isnan(c[i]))continue;
    double e=c[i]*(1+side*slip);
    double stop=e*(1-side*sl), tpx=e*(1+side*tp), best=e; int be=0; double worst=0;
    int j;
    for(j=i+1;j<n && j<=i+maxh;j++){
      if(isnan(c[j]))continue;
      double adv = side>0 ? (l[j]-e)/e : (e-h[j])/e;
      int hit = side>0 ? (l[j]<=stop) : (h[j]>=stop);
      if(hit){ double px = side>0 ? (o[j]<=stop?o[j]:stop) : (o[j]>=stop?o[j]:stop); px*=(1-side*slip);
        double r=side*(px-e)/e - tk - tk; if(adv<worst)worst=adv; ret[i]=r; ex[i]=j; mae[i]=worst; goto nx;}
      if(adv<worst)worst=adv;
      int th = side>0 ? (h[j]>=tpx) : (l[j]<=tpx);
      if(th){ ret[i]=tp - tk - mk; ex[i]=j; mae[i]=worst; goto nx;}
      double cj=c[j];
      if(side>0){ if(cj>best)best=cj; } else { if(cj<best)best=cj; }
      double fav=side*(best-e)/e;
      if(bet>0 && !be && side*(cj-e)/e>=bet){ be=1; double ns=e*(1+side*bel); if(side>0? ns>stop: ns<stop) stop=ns; }
      if(trt>0 && fav>=trt){ double ns=best*(1-side*trd); if(side>0? ns>stop: ns<stop) stop=ns; }
    }
    if(j>i+maxh) j=i+maxh; if(j>=n) j=n-1;
    { double px=c[j]*(1-side*slip); ret[i]=side*(px-e)/e - tk - tk; ex[i]=j; mae[i]=worst; }
    nx:;
  }
}
/* sequential trading over signal list within [a,b): one position at a time; compounding; margin frac*lev notional */
void run(int ns,const int*sig,const double*ret,const int*ex,const double*mae,int a,int b,double notional,
  double*out){ /* out: trades,wins,stops(ret<-0.01),final_eq,maxdd */
  double eq=500,peak=500,dd=0; int nt=0,nw=0,nsl=0,busy=-1;
  for(int k=0;k<ns;k++){ int i=sig[k]; if(i<a||i>=b)continue; if(i<=busy)continue; if(ex[i]<0||isnan(ret[i]))continue;
    if(ex[i]>=b) continue;
    double low=eq*(1+notional*mae[i]); if(peak>0){double d=(low-peak)/peak; if(d<dd)dd=d;}
    eq*= (1+notional*ret[i]); nt++; if(ret[i]>0)nw++; if(ret[i]<-0.01)nsl++;
    if(eq>peak)peak=eq; else {double d=(eq-peak)/peak; if(d<dd)dd=d;}
    busy=ex[i]; if(eq<=0){eq=0;break;} }
  out[0]=nt;out[1]=nw;out[2]=nsl;out[3]=eq;out[4]=dd;
}
