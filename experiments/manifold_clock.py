"""Synchronized loaded inference, CPU feature building and output decoding."""
from time import perf_counter
import csv
import numpy as np
import torch
from manifold_predict import RUN,OUT,Predictor
from blind_route import SEEDS,N

MODES=["frame_phys","hard","reduced","separate","joint"]


def run():
    x=np.load(OUT/"input.npz")["x"]
    with (RUN/"neural_time.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","round","mode","seconds","shared_load_s"])
        for seed in SEEDS:
            start=perf_counter()
            model=Predictor(seed)
            torch.cuda.synchronize()
            setup=perf_counter()-start
            for rnd in range(11):
                for mode in np.random.default_rng(seed+rnd).permutation(MODES):
                    torch.cuda.synchronize()
                    start=perf_counter()
                    a=model.predict(x,mode)
                    torch.cuda.synchronize()
                    elapsed=perf_counter()-start
                    w.writerow([seed,rnd,mode,elapsed,setup])
                    f.flush()
                    path=RUN/f"{mode}{seed}.npz"
                    if not rnd:
                        np.savez(path,**a)
                        print(seed,mode,elapsed,a["clip"].sum(),(a["retry"]>0).sum(),flush=True)
                    else:
                        with np.load(path) as prev:
                            for name,v in a.items():
                                np.testing.assert_array_equal(v,prev[name])


if __name__=="__main__":
    run()
