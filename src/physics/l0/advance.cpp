// One bounded chunk of accepted Brutus steps. No floating-point downcast on restart.
#include <Brutus.h>
#include <array>
#include <iostream>
#include <algorithm>
#include <stdexcept>
using R = mpreal;
using Vec = std::array<R,3>;
using State = std::vector<R>;

Vec sub(const Vec& a, const Vec& b) {
    return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}
Vec mul(const R& f, const Vec& a) { return {f*a[0], f*a[1], f*a[2]}; }
R dot(const Vec& a, const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
R norm(const Vec& a) { return sqrt(dot(a,a)); }
Vec relative(const State& s, int i, int j, int off) {
    return {s[7*i+off]-s[7*j+off], s[7*i+off+1]-s[7*j+off+1],
            s[7*i+off+2]-s[7*j+off+2]};
}
struct Result { int channel; R distance; };
// channel 0..2 = escaping body ID. 3 = three singles. -1 = no candidate.
Result classify(const State& s, bool legacy, int active) {
    const R M=s[0]+s[7]+s[14], floor("1e-12");
    R dmin("1e100"), vmin("1e100");
    bool three=true;
    for(int k=0;k<3;k++) {
        int i=(k+1)%3, j=(k+2)%3;
        R a=s[7*i], b=s[7*j], c=s[7*k], m=a+b;
        Vec x=relative(s,j,i,1), w=relative(s,j,i,4);
        Vec y=relative(s,k,i,1), z=relative(s,k,j,1);
        Vec r=sub(y,mul(b/m,x)), v=sub(relative(s,k,i,4),mul(b/m,w));
        R d=norm(x), D=norm(r);
        if(d==0) throw std::runtime_error("singular pair");
        R ein=dot(w,w)/2-m/d;
        dmin=std::min(dmin,d);
        vmin=std::min(vmin,dot(x,w)/d);
        if(D==0) { three=false; continue; }
        R eout=dot(v,v)/2-M/D;
        if(ein<=floor || eout<=floor || dot(r,v)<=0) three=false;
#ifdef HANDOFF
        // Codes 4..6 identify the outer member on a bound outbound orbit.
        // A marginal orbit may still be weakly coupled (codes 7..9).
        if(D<20 || dot(r,v)<=0 || ein>=0) continue;
#else
        if(D<20 || dot(r,v)<=0 || eout<=0 || ein>=0) continue;
        if(legacy) return {k,D};
        if(active>=0 && active!=k) continue;
#endif
        R sma=-m/(2*ein);
        R h2=dot(x,x)*dot(w,w)-dot(x,w)*dot(x,w);
        R apo=sma*(1+sqrt(std::max(R(0),1-h2/(m*sma))));
        // Upper bound on differential gravity throughout the inner orbit.
        if(D < (active<0 ? 8 : 6)*apo) continue;
        R u=apo/(D-apo);
        R tide=2*c/m*u*u*u;
        R delta=abs(c*(a/norm(y)+b/norm(z)-m/D));
#ifdef HANDOFF
        const R uncertainty=8*delta+floor;
        if(tide<R("0.001") && -ein*a*b/m>uncertainty) {
            R energy=eout*m*c/M;
            return {energy>uncertainty ? k : energy < -uncertainty ? k+4 : k+7,D};
        }
#else
        R margin=std::min(-ein*a*b/m,eout*m*c/M);
        if(tide < (active<0 ? R("0.001") : R("0.003")) &&
           margin > (active<0 ? 8 : 4)*delta + floor) return {k,D};
#endif
    }
    // Conservative outward speed test: an integrated bound on all future
    // relative accelerations is 4 M/(vmin*dmin) while radial speeds >= vmin/2.
    if(!legacy && (active<0 || active==3) && three && dmin>=20 &&
       vmin>0 && vmin*vmin*dmin>8*M) return {3,dmin};
    return {-1,0};
}

R read_real() {
    std::string word;
    if(!(std::cin>>word)) throw std::runtime_error("missing input");
    R x(word);
    if(!mpfr::isfinite(x)) throw std::runtime_error("invalid input");
    return x;
}

int main() try {
    int bits,budget,active,legacy;
    if(!(std::cin>>bits>>budget>>active>>legacy) || bits<80 || bits>4096 ||
       budget<0 || active < -1 || active>3) return 2;
    R::set_default_prec(bits);
    R tol=read_real(), cap=read_real(), end=read_real(), target=read_real(), t=read_real();
    State s(21);
    for(auto& v:s) v=read_real();
    if(tol<=0 || cap<=0 || t>end || s[0]<=0 || s[7]<=0 || s[14]<=0) return 2;
    int steps=0;
    auto emit=[&](const char* kind, Result a, const R& time, const State& state) {
        int digits=bits/3+10;
        std::cout<<kind<<" "<<steps<<" "<<a.channel<<" "<<a.distance.toString(digits)
                 <<" "<<time.toString(digits);
        for(auto& x:state) std::cout<<" "<<x.toString(digits);
        std::cout<<"\n";
        return 0;
    };
    auto status=[&](const State& state) {
        if(legacy==2 && active<0 && classify(state,true,-1).channel>=0) return 2;
        auto a=classify(state,legacy==1,active);
        if(active<0) return a.channel<0 ? 0 : 1;
        if(a.channel!=active) return -1;
        return a.distance>=target ? 1 : 0;
    };
    auto event=[&](const State& state,const R& time) {
        int code=status(state);
        if(code==2) return emit("legacy",classify(state,true,-1),time,state);
        return emit(code<0 ? "revoke" : "event",classify(state,legacy==1,active),time,state);
    };
    if(status(s)) return event(s,t);
    Brutus sim(t,s,tol,bits);
    while(steps<budget && t<end) {
        if(!sim.advance_one(std::min(end,t+cap))) throw std::runtime_error("step failed");
        ++steps;
        State next=sim.get_data();
        for(auto& v:next) if(!mpfr::isfinite(v)) throw std::runtime_error("nonfinite step");
        R right=sim.get_t();
        if(status(next)) {
            R left=t;
            while(right-left>R("1e-14")) {
                R mid=(left+right)/2;
                if(mid<=left || mid>=right) throw std::runtime_error("root stalled");
                Brutus part(t,s,tol,bits);
                while(part.get_t()<mid)
                    if(!part.advance_one(mid)) throw std::runtime_error("root failed");
                auto probe=part.get_data();
                if(status(probe)) { right=mid; next=std::move(probe); }
                else left=mid;
            }
            return event(next,right);
        }
        s=std::move(next);
        t=right;
    }
    return emit(t>=end ? "window" : "checkpoint",{-1,0},t,s);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
