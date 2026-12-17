"""Fail closed on missing telemetry. Shared processor set on the Windows production host."""
import ctypes as c
from ctypes import wintypes as w
from pathlib import Path
import os, shutil, subprocess, threading, time, csv

LOCAL=Path(__file__).resolve().parents[3]/'local'
ROOT=LOCAL/'gpu_mp'
MASK=0xfffc0000
GAMES={'yuanshen.exe','genshinimpact.exe'}
api=c.WinDLL('kernel32',use_last_error=True)
api.CreateToolhelp32Snapshot.restype=w.HANDLE
api.CloseHandle.argtypes=[w.HANDLE]
class Entry(c.Structure):
    _fields_=[('size',w.DWORD),('usage',w.DWORD),('pid',w.DWORD),('heap',c.c_size_t),
              ('module',w.DWORD),('threads',w.DWORD),('parent',w.DWORD),('priority',w.LONG),
              ('flags',w.DWORD),('name',w.WCHAR*260)]

def restrict():
    if not __debug__: raise RuntimeError("Assertions required")
    p=c.c_void_p(-1)
    allowed,system=c.c_size_t(),c.c_size_t()
    if not api.GetProcessAffinityMask(p,c.byref(allowed),c.byref(system)):
        raise c.WinError(c.get_last_error())
    mask=allowed.value & MASK
    if not mask or mask.bit_count()*2>=system.value.bit_count():
        raise RuntimeError("CPU mask incompatible with this host")
    if not api.SetProcessAffinityMask(p,c.c_size_t(mask)) or not api.SetPriorityClass(p,0x4000):
        raise c.WinError(c.get_last_error())
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[key]='1'
    return mask

def gaming(names=GAMES):
    handle=api.CreateToolhelp32Snapshot(2,0)
    if handle==c.c_void_p(-1).value: return True
    try:
        e=Entry()
        e.size=c.sizeof(e)
        h=w.HANDLE(handle)
        if not api.Process32FirstW(h,c.byref(e)): return True
        while True:
            if e.name.casefold() in names: return True
            if not api.Process32NextW(h,c.byref(e)):
                return c.get_last_error()!=18
    finally:
        api.CloseHandle(handle)

def guard():
    if (ROOT/'PAUSE').exists(): raise SystemExit('Paused')
    if not all((LOCAL/p).exists() for p in ('handoff_build/DATA_ONLY','early_handoff/PAUSE','stream256/PAUSE')):
        raise RuntimeError('Data-only / old stream lockout missing')
    if shutil.disk_usage(LOCAL).free < 48*2**30: raise SystemExit('Low disk reserve')

def policy(temp,game,hot):
    hot=temp>=87 or (hot and temp>80)
    return (0 if game or hot else .45 if temp>=85 else .7 if temp>=83 else .92),hot

class Governor:
    def __init__(self):
        restrict()
        ROOT.mkdir(exist_ok=True)
        guard()
        self.last=None
        self.hot=False
        self.next_check=self.hold=self.ready=0.
        self.mode=None
        self.process=None
        self.start_monitor()
    def start_monitor(self):
        fields='temperature.gpu,utilization.gpu,power.draw,clocks.sm,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons_counters.hw_thermal_slowdown'
        p=subprocess.Popen(['nvidia-smi','-i','0','--query-gpu='+fields,'--format=csv,noheader,nounits','-l','1'],
            stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        self.process=p
        def read():
            with (ROOT/('thermal.csv' if not os.getenv('MP_TEST') else 'test_thermal.csv')).open('a',buffering=1,newline='') as f:
                for row in csv.reader(p.stdout,skipinitialspace=True):
                    if len(row)!=8 or not row[0].isdigit(): continue
                    self.last=(time.monotonic(),int(row[0]))
                    csv.writer(f).writerow([round(time.time(),3),*row,self.mode])
        threading.Thread(target=read,daemon=True).start()
    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
    def wait(self):
        while True:
            now=time.monotonic()
            if now>=self.next_check:
                guard()
                if gaming(): self.hold=now+15
                self.next_check=now+.25
                if self.process.poll() is not None: raise RuntimeError('GPU monitor exited')
            if self.last is None or now-self.last[0]>4:
                mode='telemetry'
                duty=0
            else:
                duty,self.hot=policy(self.last[1],now<self.hold,self.hot)
                mode='game' if now<self.hold else 'hot' if self.hot else 'run'
            if mode!=self.mode:
                self.mode=mode
                print(time.ctime(),'mode',mode,flush=True)
            if duty and now>=self.ready:
                self.duty=duty
                return now
            time.sleep(.2 if not duty else min(.05,self.ready-now))
    def charge(self,begin):
        now=time.monotonic()
        self.ready=now+(now-begin)*(1/self.duty-1)
