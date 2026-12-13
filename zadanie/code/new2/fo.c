void fill_out(const double*o,const double*h,const double*l,int start,int end,int side,double lim,double sl,double tp,int maxwait,int maxhold,int*res,double*pnl){
 int f=-1,t; int e1=start+maxwait<end?start+maxwait:end;
 for(t=start;t<e1;t++){ if(side==1&&l[t]<=lim){f=t;break;} if(side==-1&&h[t]>=lim){f=t;break;} }
 if(f<0){*res=0;*pnl=0;return;}
 double e=lim; if(side==1&&o[f]<lim)e=o[f]; if(side==-1&&o[f]>lim)e=o[f];
 double slp=e*(1-sl*side),tpp=e*(1+tp*side); int e2=f+maxhold<end?f+maxhold:end;
 for(t=f;t<e2;t++){
  if(side==1){ if(l[t]<=slp){*res=2;*pnl=-sl*100-0.21;return;} if(h[t]>=tpp){*res=1;*pnl=tp*100-0.04;return;} }
  else { if(h[t]>=slp){*res=2;*pnl=-sl*100-0.21;return;} if(l[t]<=tpp){*res=1;*pnl=tp*100-0.04;return;} }
 }
 *res=3;*pnl=0;}
