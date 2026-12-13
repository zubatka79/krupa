#include <stdint.h>
void label(const double*o,const double*h,const double*l,int n,double sl,double tp,int H,int8_t*lg,int8_t*sh){
 for(int i=0;i<n;i++){lg[i]=-1;sh[i]=-1; if(i+1>=n)continue; double e=o[i+1];
  double ls=e*(1-sl),lt=e*(1+tp),ss=e*(1+sl),st=e*(1-tp); int dl=0,ds=0;
  for(int j=i+1;j<n&&j<=i+H&&!(dl&&ds);j++){
   if(!dl){ if(l[j]<=ls){lg[i]=0;dl=1;} else if(h[j]>=lt){lg[i]=1;dl=1;} }
   if(!ds){ if(h[j]>=ss){sh[i]=0;ds=1;} else if(l[j]<=st){sh[i]=1;ds=1;} }
  }}}
