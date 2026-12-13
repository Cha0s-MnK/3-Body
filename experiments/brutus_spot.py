"""Frozen Brutus spot check. Inputs and GPU endpoints are never overwritten."""
from concurrent.futures import ThreadPoolExecutor
import subprocess,json,hashlib
from pathlib import Path
import numpy as np
from audit_endpoints import Com,Norm
from phase_data import DATA

ROOT = Path("local/brutus_cpu")
EXE = ROOT/"brutus.exe"
CACHE = ROOT/"runs"
CACHE.mkdir(exist_ok=True)
TIERS = [(96,"1e-10",".5","1e-10"),(144,"1e-14",".25","1e-12"),(192,"1e-18",".125","1e-13")]
binary = hashlib.sha256(EXE.read_bytes()).hexdigest()


def run(x,tier):
    bits,tol,cap,width = TIERS[tier]
    m = x[:3]
    s = Com(m[None,:],np.r_[x[3],0,0,x[6:9]][None,:],np.r_[x[4:6],0,x[9:]][None,:])[0]
    period = 2*np.pi/np.sqrt(1-m[2])
    line = f"{bits} {tol} {100*period:.17g} {cap} {width}\n"
    line += " ".join(f"{a:.17g}" for a in np.c_[m,s].ravel())+"\n"
    file = CACHE/(hashlib.sha256((binary+line).encode()).hexdigest()+".json")
    if not file.exists():
        try:
            p = subprocess.run([str(EXE)],input=line,text=True,capture_output=True,
                               timeout=160,check=True)
            result=json.loads(p.stdout)
        except subprocess.TimeoutExpired:
            return None
        file.write_text(json.dumps(result))
    row=json.loads(file.read_text())
    if row["status"]!="exit":
        return None
    assert abs(row["radius"]-20)<1e-7 and row["root_width"]<=float(width)*1.001
    return (np.array(row["state"]).reshape(3,7)[:,1:],row["time"],5-sum(row["binary"]))


def compare(a,b,period):
    if a is None or b is None or a[2]!=b[2]:
        return np.full(3,np.inf)
    diff=a[0]-b[0]
    return np.array([abs(a[1]-b[1])/period,Norm(diff[:,:3]).max(),Norm(diff[:,3:]).max()])


def check(row):
    group,block,j,band,x,ref = row
    period = 2*np.pi/np.sqrt(1-x[2])
    a,b = run(x,0),run(x,1)
    tier=144
    def good(a,b):
        return np.max(compare(a,b,period)*[period,1,1])<=1e-5
    if not good(a,b):
        a,b=b,run(x,2)
        tier=192
    valid=good(a,b)
    err=compare(b,ref,period) if valid else np.full(3,np.inf)
    ratio=max(err*[1,1,10])
    return [group,block,j,band,tier,int(valid),int(valid and b[2]==ref[2]),*err,
            int(ratio<=1),int(ratio<=.01),int(valid and np.max(err*[period,1,1])<=1e-5)]


def samples():
    with np.load(DATA) as d:
        # Recover original float64 inputs directly from the audited archives.
        from audit_endpoints import Load
        _,_,_,raw,_,_,_,v,t=Load()
        x=raw[v|t]
        for j in range(6):
            yield ("legacy",-1,j,-1,x[j],(d["truth"][j],d["t"][j]*2*np.pi/np.sqrt(1-x[j,2]),d["k"][-855+j]))
    for block in range(16):
        with np.load(f"local/million_v1/block_{block:02d}.npz") as d:
            band=np.digitize(d["q"],[.2,.5])
            x,s,t,k,keep=[d[name] for name in ("x","s","t","k","keep")]
            for z in range(3):
                rng=np.random.default_rng([2026121319,block,z])
                pool=np.flatnonzero(keep & (band==z))
                pilot=rng.choice(pool,4,replace=False)
                extra=rng.choice(np.setdiff1d(pool,pilot),28,replace=False)
                for j in np.r_[pilot,extra]:
                    yield ("gpu",block,j,z,x[j],(s[j],t[j],k[j]))


if __name__=="__main__":
    rows=list(samples())
    assert len(rows)==1542
    out=ROOT/"audit1536.csv"
    with out.open("w") as f,ThreadPoolExecutor(12) as pool:
        print("source,block,row,band,bits,converged,pair,dt_P0,dr,dv,strict,one_percent,absolute_1e_minus5",file=f)
        for group in (rows[:6],rows[6:]):
            for result in pool.map(check,group):
                print(*result,sep=",",file=f,flush=True)
                if result[0]=="legacy":
                    assert result[-1]==1, result
