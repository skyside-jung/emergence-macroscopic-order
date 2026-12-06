// Periodic same-sign clusters. Weighted DSU stores unwrapped coordinate offsets.
#include <vector>
#include <algorithm>
#include <cstdint>
struct DSU {
 int L,N; std::vector<int> p,s,x,y,w;
 DSU(int l):L(l),N(l*l),p(N),s(N,1),x(N,0),y(N,0),w(N,0){for(int i=0;i<N;i++)p[i]=i;}
 int find(int a){if(p[a]==a)return a; int b=p[a],r=find(b);x[a]+=x[b];y[a]+=y[b];p[a]=r;return r;}
 void edge(int a,int b,int dx,int dy){
   int ra=find(a),rb=find(b),X=x[a]+dx-x[b],Y=y[a]+dy-y[b];
   if(ra==rb){if(X)w[ra]|=1;if(Y)w[ra]|=2;return;}
   if(s[ra]>=s[rb]) {p[rb]=ra;x[rb]=X;y[rb]=Y;s[ra]+=s[rb];w[ra]|=w[rb];}
   else {p[ra]=rb;x[ra]=-X;y[ra]=-Y;s[rb]+=s[ra];w[rb]|=w[ra];}
 }
 void reset(){for(int i=0;i<N;i++){p[i]=i;s[i]=1;x[i]=y[i]=w[i]=0;}}
};
extern "C" void wrapping_batch(const int8_t *a,int L,int batch,int32_t *o){
 DSU d(L);int N=d.N;
 for(int k=0;k<batch;k++,a+=N,o+=4){
  d.reset();
  for(int j=0;j<L;j++)for(int i=0;i<L;i++){
   int v=j*L+i,b=j*L+(i+1==L?0:i+1),c=(j+1==L?0:j+1)*L+i;
   if(a[v]==a[b])d.edge(v,b,1,0);
   if(a[v]==a[c])d.edge(v,c,0,1);
  }
  int m=0,flags=0,both=0,wm=0;
  for(int i=0;i<N;i++)if(d.p[i]==i){m=std::max(m,d.s[i]);flags|=d.w[i];if(d.w[i]==3)both=1;if(d.w[i])wm=std::max(wm,d.s[i]);}
  o[0]=m;o[1]=flags;o[2]=both;o[3]=wm;
 }
}
