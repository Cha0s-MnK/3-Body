"""Audit all new inputs, including censoring and escalations."""
import csv,hashlib,json
import numpy as np
from brutus_spot import TIERS,CACHE,binary,Com,Norm
from blind_route import OUT,N
from resonance_scan import scan
from audit_endpoints import Jacobi
from budget_rk import Energy
from refined_score import angular


def cached(x,tier):
    bits,tol,cap,width=TIERS[tier]
    m=x[:3]
    s=Com(m[None,:],np.r_[x[3],0,0,x[6:9]][None,:],np.r_[x[4:6],0,x[9:]][None,:])[0]
    period=2*np.pi/np.sqrt(1-m[2])
    line=f"{bits} {tol} {100*period:.17g} {cap} {width}\n"
    line+=" ".join(f"{a:.17g}" for a in np.c_[m,s].ravel())+"\n"
    path=CACHE/(hashlib.sha256((binary+line).encode()).hexdigest()+".json")
    return json.loads(path.read_text())["status"] if path.exists() else "missing"


def main():
    d=np.load(OUT/"reference.npz")
    x,s,k,t,bits,err=[d[z] for z in ("x","s","k","t","bits","err")]
    np.testing.assert_array_equal(x,np.load(OUT/"input.npz")["x"])
    ok=k>=0
    m=x[:,:3]
    z=np.zeros((len(x),1))
    initial=Com(m,np.c_[x[:,3],z,z,x[:,6:9]],np.c_[x[:,4:6],z,x[:,9:]])
    de=abs(Energy(initial,m)-Energy(s,m))
    dl=Norm(angular(initial,m)-angular(s,m))
    u,r=Jacobi(s[ok],m[ok],k[ok])
    assert np.all(abs(Norm(r[:,:3])-20)<1e-6)
    assert ((r[:,:3]*r[:,3:]).sum(1)>0).all()
    assert (Norm(r[:,3:])**2>.1).all()
    assert (Norm(u[:,3:])**2*Norm(u[:,:3])<2*(1-m[ok,k[ok]])).all()
    assert np.all(err[ok]<=1e-5)
    periods=t*np.sqrt(1-m[:,2])/(2*np.pi)
    assert ((periods[ok]>0)&(periods[ok]<=100)).all()
    count=scan(x,periods,32)
    fine=scan(x,periods,8)
    np.savez(OUT/"long.npz",count=count,fine=fine)
    a=np.load(OUT/"fine.npz")
    match=ok&(a["k"][N:]==k)
    diff=s-a["s"][N:]
    dt=abs(a["t"][N:]-t)
    dr=Norm(diff[:,:,:3]).max(1)
    dv=Norm(diff[:,:,3:]).max(1)
    with (OUT/"audit.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("row,band,hash,ref96,ref144,ref192,bits,converged,max_delta,k,periods,abs_dE,norm_dL,trough32,trough8,gpu_k,dt,dr,dv".split(","))
        for i,xx in enumerate(x):
            status=[cached(xx,j) for j in range(2+(bits[i]==192))]
            if bits[i]==144:
                status.append("")
            if ok[i]:
                assert status[0:2 if bits[i]==144 else 3][-1]=="exit"
            w.writerow([i,i%3,hashlib.sha256(xx.tobytes()).hexdigest()[:16],*status,bits[i],int(ok[i]),
                        *([err[i],k[i],periods[i],de[i],dl[i],count[i],fine[i]] if ok[i] else [""]*7),
                        a["k"][N+i],*([dt[i],dr[i],dv[i]] if match[i] else [""]*3)])
    print("accepted, long, changed labels, max dE, max dL",ok.sum(),(count>=2).sum(),
          sum((count>=2)!=(fine>=2)),de[ok].max(),dl[ok].max())


if __name__=="__main__":
    main()
