// Research kernel only. Compile with --fmad=false; only explicit FMA may contract.
#define DEV __device__ __forceinline__
struct D {
    double hi,lo;
    DEV D(double a=0,double b=0):hi(a),lo(b){}
};
DEV D sum2(double a,double b){
    double s=a+b,t=s-a;
    return {s,(a-(s-t))+(b-t)};
}
DEV D operator+(D a,D b){
    D s=sum2(a.hi,b.hi),t=sum2(a.lo,b.lo);
    D u=sum2(s.hi,s.lo+t.hi);
    return sum2(u.hi,u.lo+t.lo);
}
DEV D operator-(D a){return {-a.hi,-a.lo};}
DEV D operator-(D a,D b){return a+(-b);}
DEV D operator*(D a,D b){
    double p=a.hi*b.hi;
    return sum2(p,__fma_rn(a.hi,b.hi,-p)+(a.lo*b.hi+a.hi*b.lo));
}
DEV D operator/(D a,D b){
    double q=a.hi/b.hi;
    D r=a-b*D(q);
    return sum2(q,r.hi/b.hi);
}
DEV bool operator<(D a,D b){return a.hi<b.hi || (a.hi==b.hi && a.lo<b.lo);}
DEV bool operator>(D a,D b){return b<a;}
DEV D root(D a){
    if(a.hi==0)return D(0);
    double s=sqrt(a.hi);
    return sum2(s,(__fma_rn(-s,s,a.hi)+a.lo)/(2*s));
}
struct V { D x,y,z; };
DEV V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
DEV V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
DEV V operator*(V a,D f){return {a.x*f,a.y*f,a.z*f};}
DEV D dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
DEV D norm(V a){return root(dot(a,a));}
struct S { V r[3],v[3]; };

// Inverse distance cubed via one DD Newton correction to the binary64 seed.
__device__ __noinline__ void kick(S &a,const D *m,D dt){
    for(int i=0;i<3;i++){
        int j=(i+1)%3;
        V x=a.r[j]-a.r[i];
        D q=dot(x,x),u=1./sqrt(q.hi);
        u=u+u*(D(1)-q*(u*u))*D(.5);
        V g=x*(dt*u*u*u);
        a.v[i]=a.v[i]+g*m[j];
        a.v[j]=a.v[j]-g*m[i];
    }
}

// Extrapolate symmetric kick-drift-kick paths to zero squared substep.
// Weight k^(2*(N-1)) / product_{j!=k}(k*k-j*j). Integers exact for N=7.
__device__ __noinline__ void advance(const S &s,const D *m,D h,S &out){
    const int N=7;
    out=S{};
    #pragma unroll 1
    for(int k=1;k<=N;k++){
        double num=1,den=1;
        for(int j=1;j<=N;j++)if(j!=k){num*=k*k;den*=k*k-j*j;}
        D w=D(num)/D(den),dt=h/D(k);
        S a=s;
        kick(a,m,dt*D(.5));
        for(int n=1;n<=k;n++){
            for(int i=0;i<3;i++)a.r[i]=a.r[i]+a.v[i]*dt;
            kick(a,m,n==k?dt*D(.5):dt);
        }
        for(int i=0;i<3;i++){
            out.r[i]=out.r[i]+(a.r[i]-s.r[i])*w;
            out.v[i]=out.v[i]+(a.v[i]-s.v[i])*w;
        }
    }
    for(int i=0;i<3;i++){
        out.r[i]=out.r[i]+s.r[i];
        out.v[i]=out.v[i]+s.v[i];
    }
}

// Mirror advance.cpp under HANDOFF, including bound and marginal outer orbits.
__device__ __noinline__ int classify(const S &s,const D *m){
    D M=m[0]+m[1]+m[2],floor=D(1)/D(1e12),rmin=1e100,vmin=1e100;
    bool single=true;
    #pragma unroll 1
    for(int k=0;k<3;k++){
        int i=(k+1)%3,j=(k+2)%3;
        D b=m[i]+m[j];
        V x=s.r[j]-s.r[i],v=s.v[j]-s.v[i],y=s.r[k]-s.r[i];
        V R=y-x*(m[j]/b),Vout=s.v[k]-s.v[i]-v*(m[j]/b);
        D d=norm(x),r=norm(R),vr=dot(x,v)/d;
        if(d<rmin)rmin=d;
        if(vr<vmin)vmin=vr;
        if(!(r>0)){single=false;continue;}
        D u=dot(v,v)*.5-b/d,e=dot(Vout,Vout)*.5-M/r;
        bool outward=dot(R,Vout)>0;
        single=single && u>floor && e>floor && outward;
        if(r<20 || !outward || !(u<0))continue;
        D a=-b/(u*2),rv=dot(x,v),h2=dot(x,x)*dot(v,v)-rv*rv;
        D e2=D(1)-h2/(b*a),Q=a*(D(1)+root(e2>0?e2:D(0)));
        if(r<Q*8)continue;
        D t=Q/(r-Q);
        if(!(D(2)*m[k]/b*t*t*t<D(1)/D(1000)))continue;
        D diff=m[i]/norm(y)+m[j]/norm(s.r[k]-s.r[j])-b/r;
        D lim=D(8)*m[k]*(diff<0?-diff:diff)+floor;
        D E=e*b*m[k]/M;
        if(-u*m[i]*m[j]/b>lim)return E>lim?k:E< -lim?k+4:k+7;
    }
    return single && !(rmin<20) && vmin>0 && vmin*vmin*rmin>M*8?3:-1;
}

// 18 high, 18 low, 3 masses, t_hi, t_lo, cap, eta, channel, steps, min pair distance.
extern "C" __global__ void go(double *data,int size,int limit){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=size)return;
    double *p=data+46*id;
    if(limit==0){ // arithmetic audit
        D a(p[0],p[1]),b(p[2],p[3]),z[]={a+b,a-b,a*b,a/b,root(a)};
        for(int j=0;j<5;j++){p[4+j*2]=z[j].hi;p[5+j*2]=z[j].lo;}
        return;
    }
    if(p[43]!=-1)return;
    S s;
    D m[3],t(p[39],p[40]),end=p[41];
    for(int i=0;i<3;i++){
        m[i]=p[36+i];
        D a[6];
        for(int j=0;j<6;j++)a[j]=D(p[6*i+j],p[18+6*i+j]);
        s.r[i]={a[0],a[1],a[2]};s.v[i]={a[3],a[4],a[5]};
    }
    for(int n=0;n<limit && t<end;n++){
        double tau=1e100;
        for(int i=0;i<3;i++){
            int j=(i+1)%3;
            V r=s.r[j]-s.r[i],v=s.v[j]-s.v[i];
            double q=dot(r,r).hi,d=sqrt(q);
            p[45]=fmin(p[45],d);
            tau=fmin(tau,q/(dot(v,v).hi+(m[i].hi+m[j].hi)/d));
        }
        D h=fmin(.5,p[42]*sqrt(tau));
        if(end-t<h)h=end-t;
        if(!(t+h>t)){p[43]=-2;break;}
        S next;
        advance(s,m,h,next);
        p[44]++;
        if(!isfinite(dot(next.r[0],next.r[0]).hi+dot(next.r[1],next.r[1]).hi+dot(next.r[2],next.r[2]).hi)){
            p[43]=-2;break;
        }
        if(classify(next,m)>=0){
            D lo=0,hi=h;
            for(int b=0;b<48;b++){
                D mid=(lo+hi)*.5;
                S y;advance(s,m,mid,y);
                if(classify(y,m)>=0){hi=mid;next=y;}else lo=mid;
            }
            t=t+hi;s=next;p[43]=classify(s,m);break;
        }
        s=next;t=t+h;
    }
    for(int i=0;i<3;i++){
        D a[]={s.r[i].x,s.r[i].y,s.r[i].z,s.v[i].x,s.v[i].y,s.v[i].z};
        for(int j=0;j<6;j++){p[6*i+j]=a[j].hi;p[18+6*i+j]=a[j].lo;}
    }
    p[39]=t.hi;p[40]=t.lo;
}
