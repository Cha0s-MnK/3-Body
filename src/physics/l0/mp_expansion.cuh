// Non-overlapping binary64 expansion, most significant limb first.
// --fmad=false is required. Only explicit FMA is used for exact product residuals.
#define DEV __device__ __forceinline__
#define FN __device__ __noinline__
struct D{
    double hi,tail[LIMBS-1];
    DEV D(double v=0):hi(v),tail{}{}
    DEV double& operator[](int i){return i?tail[i-1]:hi;}
};
DEV D load(double *p,int n){
    D v;
    #pragma unroll
    for(int i=0;i<LIMBS;i++)v[i]=p[n*i];
    return v;
}
DEV void store(double *p,int n,D v){
    #pragma unroll
    for(int i=0;i<LIMBS;i++)p[n*i]=v[i];
}
DEV double absorb(double &a,double b){
    double s=a+b,t=s-a,e=(a-(s-t))+(b-t);
    a=s;
    return e;
}
DEV void inject(D &a,double v,int k){
    #pragma unroll
    for(int j=0;j<LIMBS;j++)if(j>=k)v=absorb(a[j],v);
}
DEV D pack(D a){
    // Collapse small terms first, then propagate residuals after cancellation.
    #pragma unroll
    for(int i=LIMBS-2;i>=0;i--)a[i+1]=absorb(a[i],a[i+1]);
    D r;
    #pragma unroll
    for(int i=0;i<LIMBS;i++)inject(r,a[i],0);
    return r;
}
FN D operator+(D a,D b){
    #pragma unroll
    for(int i=0;i<LIMBS;i++)inject(a,b[i],i);
    return pack(a);
}
DEV D operator-(D a){
    #pragma unroll
    for(int i=0;i<LIMBS;i++)a[i]=-a[i];
    return a;
}
DEV D operator-(D a,D b){return a+(-b);}
FN D operator*(D a,D b){
    D r;
    #pragma unroll
    for(int k=0;k<LIMBS;k++){
        #pragma unroll
        for(int i=0;i<=k;i++){
            double x=a[i],y=b[k-i],p=x*y;
            inject(r,p,k);
            if(k+1<LIMBS)inject(r,__fma_rn(x,y,-p),k+1);
        }
    }
    return pack(r);
}
FN D operator/(D a,D b){
    D r;
    #pragma unroll 1
    for(int j=0;j<LIMBS;j++){
        double q=a.hi/b.hi;
        r[j]=q;
        if(j+1<LIMBS)a=a-b*D(q);
    }
    return pack(r);
}
DEV bool operator<(D a,D b){
    for(int i=0;i<LIMBS;i++)if(a[i]!=b[i])return a[i]<b[i];
    return false;
}
DEV bool operator>(D a,D b){return b<a;}
FN D root(D a){
    if(a.hi==0)return D();
    D u=1./sqrt(a.hi);
    for(int i=0;i<2;i++)u=u+u*(D(1)-a*(u*u))*D(.5);
    return a*u;
}
