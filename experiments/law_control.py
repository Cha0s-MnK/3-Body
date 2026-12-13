"""Matched free density control and a finer compact-catalog integration."""
from time import perf_counter
import sys
import numpy as np
from law_clock import ROOT,Law,Compile,batch,compact,torch

x=np.load(ROOT/"x.npy")
if "--fine" in sys.argv:
    kernel=Compile(per_row=True)
    start=perf_counter()
    a,steps=batch(kernel,x,262144,.00625,compact)
    elapsed=perf_counter()-start
    np.savez(ROOT/"out_fine_tight.npz",out=a,steps=steps,seconds=elapsed)
    print("fine tight",elapsed,sum(a[:,0]>=0),flush=True)
else:
    tight="--compact" in sys.argv
    model=Law(tight,direct=True)
    model.sample(x[:300],8,371)
    elapsed=[]
    for _ in range(3):
        torch.cuda.synchronize()
        start=perf_counter()
        p,d=model.sample(x,8,371)
        torch.cuda.synchronize()
        elapsed.append(perf_counter()-start)
    np.savez(ROOT/("out_direct_tight.npz" if tight else "out_direct.npz"),draws=d,probs=p,seconds=elapsed)
    print("direct",elapsed)
