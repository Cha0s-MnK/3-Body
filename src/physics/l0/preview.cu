// GPU-only provisional trajectories. State rows contain xyz,vxyz for each star.
struct V { double x,y,z; };
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(V a,double t){return {a.x*t,a.y*t,a.z*t};}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double length(V a){return sqrt(dot(a,a));}
struct S { V r[3],v[3]; };
__device__ S add(const S &a,const S &b,double t){
    S z;
    #pragma unroll
    for(int i=0;i<3;i++){z.r[i]=a.r[i]+b.r[i]*t;z.v[i]=a.v[i]+b.v[i]*t;}
    return z;
}
__device__ S rate(const S &s,double *m){
    S a={};
    #pragma unroll
    for(int i=0;i<3;i++){
        int j=(i+1)%3;
        V x=s.r[j]-s.r[i];
        double q=dot(x,x);
        V g=x*(1/(q*sqrt(q)));
        a.r[i]=s.v[i];
        a.v[i]=a.v[i]+g*m[j];
        a.v[j]=a.v[j]-g*m[i];
    }
    return a;
}
__device__ S rk(const S &s,double *m,double h){
    S a=rate(s,m),b=rate(add(s,a,h/2),m),c=rate(add(s,b,h/2),m),d=rate(add(s,c,h),m);
    return add(add(add(add(s,a,h/6),b,h/3),c,h/3),d,h/6);
}
__device__ S step(const S &s,double *m,double h){
    S f=rk(rk(s,m,h/2),m,h/2);
    S b=rk(s,m,h);
    #pragma unroll
    for(int i=0;i<3;i++){
        f.r[i]=f.r[i]+(f.r[i]-b.r[i])*(1./15);
        f.v[i]=f.v[i]+(f.v[i]-b.v[i])*(1./15);
    }
    return f;
}
__device__ int classify(const S &s,double *m){
    double dmin=1e100,vmin=1e100,M=m[0]+m[1]+m[2];
    bool three=true;
    #pragma unroll
    for(int k=0;k<3;k++){
        int i=(k+1)%3,j=(k+2)%3;
        double b=m[i]+m[j];
        V x=s.r[j]-s.r[i],w=s.v[j]-s.v[i];
        V R=s.r[k]-s.r[i]-x*(m[j]/b),v=s.v[k]-s.v[i]-w*(m[j]/b);
        double d=length(x),D=length(R),u=dot(w,w)/2-b/d,z=dot(v,v)/2-M/D;
        dmin=fmin(d,dmin);vmin=fmin(vmin,dot(x,w)/d);
        three=three && u>1e-12 && z>1e-12 && dot(R,v)>0;
        if(D<20 || dot(R,v)<=0 || u>=0)continue;
        double a=-b/(2*u),h2=dot(x,x)*dot(w,w)-dot(x,w)*dot(x,w);
        double Q=a*(1+sqrt(fmax(0.,1-h2/(b*a)))),q=Q/(D-Q);
        if(D<8*Q || 2*m[k]/b*q*q*q>=.001)continue;
        double lim=8*m[k]*fabs(m[i]/length(s.r[k]-s.r[i])+m[j]/length(s.r[k]-s.r[j])-b/D)+1e-12;
        double E=z*b*m[k]/M;
        if(-u*m[i]*m[j]/b>lim)return E>lim?k:E< -lim?k+4:k+7;
    }
    return three && dmin>=20 && vmin>0 && vmin*vmin*dmin>8*M?3:-1;
}
extern "C" __global__ void go(double *data,int size,int limit){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=size)return;
    double *p=data+id*26;
    if(p[24]!=-1 || p[21]>=p[22])return;
    S s;
    double m[3],t=p[21];
    #pragma unroll
    for(int i=0;i<3;i++){
        m[i]=p[18+i];
        s.r[i]={p[6*i],p[6*i+1],p[6*i+2]};
        s.v[i]={p[6*i+3],p[6*i+4],p[6*i+5]};
    }
    int code=-1,n=0;
    while(n<limit && t<p[22]){
        double tau=1e100;
        #pragma unroll
        for(int i=0;i<3;i++){
            int j=(i+1)%3;
            V r=s.r[j]-s.r[i],v=s.v[j]-s.v[i];
            tau=fmin(tau,dot(r,r)/(dot(v,v)+(m[i]+m[j])/length(r)));
        }
        double h=fmin(p[22]-t,p[23]*sqrt(tau));
        if(!(t+h>t)){code=-2;break;}
        S next=step(s,m,h);
        ++n;
        if(!isfinite(dot(next.r[0],next.r[0])+dot(next.r[1],next.r[1])+dot(next.r[2],next.r[2]))){code=-2;break;}
        if(classify(next,m)>=0){
            double lo=0,hi=h;
            for(int b=0;b<42;b++){
                double mid=(lo+hi)/2;
                S y=step(s,m,mid);
                if(classify(y,m)>=0){hi=mid;next=y;}else lo=mid;
            }
            t+=hi;s=next;code=classify(s,m);break;
        }
        t+=h;s=next;
    }
    #pragma unroll
    for(int i=0;i<3;i++){
        p[6*i]=s.r[i].x;p[6*i+1]=s.r[i].y;p[6*i+2]=s.r[i].z;
        p[6*i+3]=s.v[i].x;p[6*i+4]=s.v[i].y;p[6*i+5]=s.v[i].z;
    }
    p[21]=t;p[24]=code;p[25]+=n;
}
