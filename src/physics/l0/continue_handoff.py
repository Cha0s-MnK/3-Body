"""Finish each cohort before freezing labels and retraining. Run from repo root."""
from pathlib import Path
import os
import subprocess
import sys
from handoff import DIR, e, run, single_writer, read, SIZES

HERE=Path(__file__).resolve().parent


def stage(window,tiers):
    if window>256:
        raise ValueError('Retired window. Use cap256.py')
    if (DIR/'PAUSE').exists():
        raise SystemExit('Paused at a checkpoint')
    out=e.ROOT/f'local/handoff_{window}p_{tiers}tiers'
    if not (out/'audit.csv').exists():
        with single_writer(DIR):
            run(window,tiers)
        if (DIR/'PAUSE').exists():
            raise SystemExit('Paused at a checkpoint')
        for split,n in SIZES.items():
            for i in range(n):
                r=read(DIR/f'{split}_{i:03}.json')
                if r['status']!='exit' and r['horizon']!=window:
                    # A lower-window disagreement at the precision ceiling stays quarantined.
                    if r['status']!='review' or len(r['tracks'])!=tiers:
                        raise ValueError((split,i,r['status']))
        subprocess.run([sys.executable,'-B',HERE/'freeze.py',out],check=True)
    if (e.ROOT/'local/handoff_build/DATA_ONLY').exists():
        print('data only',out,flush=True)
        return
    env=os.environ.copy()
    env['PYTHONPATH']=str(e.ROOT/'local/torchlib')+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,'-B',HERE/'train_handoff.py',out],env=env,check=True)
    print('trained',out,flush=True)


if __name__=='__main__':
    if (e.ROOT/'local/handoff_build/DATA_ONLY').exists():
        raise SystemExit('Use cap256.py for L0/L1')
    DIR.mkdir(exist_ok=True)
    with single_writer(e.ROOT/'local/handoff_build'):
        for window in map(int,sys.argv[1:]):
            stage(window,4)
