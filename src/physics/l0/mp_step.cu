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
        for(int jn=0;jn<(LIMBS>2?2:1);jn++)u=u+u*(D(1)-q*(u*u))*D(.5);
        V g=x*(dt*u*u*u);
        a.v[i]=a.v[i]+g*m[j];
        a.v[j]=a.v[j]-g*m[i];
    }
}

// Extrapolate symmetric kick-drift-kick paths to zero squared substep.
// Weight k^(2*(N-1)) / product_{j!=k}(k*k-j*j). Integers exact for N=7.
__device__ __noinline__ double advance(const S &s,const D *m,D h,S &out){
    S low{};
    const int N=7;
    out=S{};
    #pragma unroll 1
    for(int k=1;k<=N;k++){
        double num=1,den=1;
        for(int j=1;j<=N;j++)if(j!=k){num*=k*k;den*=k*k-j*j;}
        D w=D(num)/D(den),dt=h/D(k);
        D wl=D(num/(k*k))/D(den)*(k*k-N*N);
        S a=s;
        kick(a,m,dt*D(.5));
        for(int n=1;n<=k;n++){
            for(int i=0;i<3;i++)a.r[i]=a.r[i]+a.v[i]*dt;
            kick(a,m,n==k?dt*D(.5):dt);
        }
        for(int i=0;i<3;i++){
            low.r[i]=low.r[i]+(a.r[i]-s.r[i])*wl;
            low.v[i]=low.v[i]+(a.v[i]-s.v[i])*wl;
            out.r[i]=out.r[i]+(a.r[i]-s.r[i])*w;
            out.v[i]=out.v[i]+(a.v[i]-s.v[i])*w;
        }
    }
    double err=0.;
    for(int i=0;i<3;i++){
        V dr=out.r[i]-low.r[i],dv=out.v[i]-low.v[i];
        err=fmax(err,fmax(dot(dr,dr).hi,dot(dv,dv).hi));
        out.r[i]=out.r[i]+s.r[i];
        out.v[i]=out.v[i]+s.v[i];
    }
    return sqrt(err);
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


// 0:72 limb-major state, 72:75 masses, 75:79 time limbs, cap, hnext,
// channel (-1 ongoing, -2 failed, -3 time limit), trials, rejects, dmin, peak estimator.
extern "C" __global__ void go(double *data,int size,int limit){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=size)return;
    double *p=data+86*id;
    if(limit==0){
        D a=load(p,1),b=load(p+4,1);
        D z[]={a+b,a-b,a*b,a/b,root(a)};
        for(int j=0;j<5;j++)store(p+8+4*j,1,z[j]);
        return;
    }
    if(p[81]!=-1)return;
    S s;
    D m[3],t=load(p+75,1),end=p[79];
    for(int i=0;i<3;i++){
        m[i]=p[72+i];
        D a[6];
        for(int j=0;j<6;j++)a[j]=load(p+6*i+j,18);
        s.r[i]={a[0],a[1],a[2]};s.v[i]={a[3],a[4],a[5]};
    }
    for(int n=0;n<limit && t<end;n++){
        double tau=1e100;
        for(int i=0;i<3;i++){
            int j=(i+1)%3;
            V r=s.r[j]-s.r[i],v=s.v[j]-s.v[i];
            double q=dot(r,r).hi,d=sqrt(q);
            p[84]=fmin(p[84],d);
            tau=fmin(tau,q/(dot(v,v).hi+(m[i].hi+m[j].hi)/d));
        }
        D h=fmin(p[80],fmin(CAP,ETA*sqrt(tau)));
        bool final=!(h<end-t);
        if(final)h=end-t;
        if(!(t+h>t)){p[81]=-2;break;}
        S next;
        double err=advance(s,m,h,next);
        p[82]++;
        if(!isfinite(err)){p[81]=-2;break;}
        p[80]=h.hi*fmax(.2,fmin(2.,.9*pow(TOL/fmax(err,1e-80),1./13)));
        if(err>TOL){p[83]++; continue;}
        p[85]=fmax(p[85],err);
        bool finite=true;
        for(int i=0;i<3;i++)finite &= isfinite(dot(next.r[i],next.r[i]).hi+dot(next.v[i],next.v[i]).hi);
        if(!finite){p[81]=-2;break;}
        if(classify(next,m)>=0){
            D lo=0,hi=h;
            for(int b=0;b<48;b++){
                D mid=(lo+hi)*.5;
                S y;
                double sub=advance(s,m,mid,y);
                if(!(sub<=TOL)){finite=false;break;}
                if(classify(y,m)>=0){hi=mid;next=y;}else lo=mid;
            }
            if(!finite){p[80]=h.hi*.5;p[83]++;continue;}
            t=(final && !(hi<h))?end:t+hi;s=next;p[81]=classify(s,m);break;
        }
        s=next;t=final?end:t+h;
    }
    if(p[81]==-1 && !(t<end))p[81]=-3;
    for(int i=0;i<3;i++){
        D a[]={s.r[i].x,s.r[i].y,s.r[i].z,s.v[i].x,s.v[i].y,s.v[i].z};
        for(int j=0;j<6;j++)store(p+6*i+j,18,a[j]);
    }
    store(p+75,1,t);
}
