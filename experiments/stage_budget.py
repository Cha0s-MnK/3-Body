"""Post hoc budget comparisons at matched step ceilings."""
from time import perf_counter
import csv
import numpy as np
from stage_clock import finish,Compile,solve,RUN,OLD

CONFIG={"full8":(8192,False),"stage8":(8192,True),"full16":(16384,False),"stage16":(16384,True)}


def run():
    x=np.load(OLD/"input.npz")["x"]
    start=perf_counter()
    kernels={r:Compile(r) for r in [5,10,20]}
    setup=perf_counter()-start
    with (RUN/"budget_time.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("run,model,seconds,exits,steps,at5,at10,at20,shared_setup_s".split(","))
        for rnd in range(6):
            for name in np.random.default_rng(852+rnd).permutation(list(CONFIG)):
                limit,stage=CONFIG[name]
                start=perf_counter()
                d=finish(x,solve(kernels,x,.05,limit,stage,.0003))
                elapsed=perf_counter()-start
                dest=RUN/f"{name}.npz"
                if not rnd:
                    np.savez(dest,**d)
                else:
                    with np.load(dest) as old:
                        for key,v in d.items():
                            np.testing.assert_array_equal(v,old[key])
                w.writerow([rnd,name,elapsed,len(d["k"]),d["steps"].sum(),
                            *[sum(d["switch"]==r) for r in [5,10,20]],setup])
                f.flush()


if __name__=="__main__":
    run()
    from manifold_score import score
    score(CONFIG)
