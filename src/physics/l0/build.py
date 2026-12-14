"""Build the L0 driver against AMUSE Brutus and MPFR (local dependencies)."""
from pathlib import Path
import os
import subprocess
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "local/brutus_cpu"
OUT = ROOT / "local/l0_build"
SRC = ROOT / "local/amuse/src/amuse_brutus"
EXE = OUT / ("advance.exe" if os.name == "nt" else "advance")


def build(handoff=False):
    out = ROOT / ("local/handoff_build" if handoff else "local/l0_build")
    exe = out / ("handoff.exe" if os.name == "nt" else "handoff") if handoff else EXE
    out.mkdir(exist_ok=True)
    sources = []
    for name in ("Brutus", "Star", "Cluster", "Bulirsch_Stoer"):
        for suffix in (".h", ".cpp"):
            dest = out / (name + suffix)
            s = (SRC / "src" / dest.name).read_text()
            if dest.name == "Brutus.h":
                s = s.replace("void evolve(mpreal t_end);",
                              "bool advance_one(mpreal end);\n  void evolve(mpreal t_end);")
            if dest.name == "Brutus.cpp":
                s += """
bool Brutus::advance_one(mpreal end) {
  cl.calcAcceleration_dt();
  dt = eta*cl.dt;
  if (t+dt > end) dt = end-t;
  if (!mpfr::isfinite(dt) || dt <= 0 || t+dt <= t) return false;
  if (!bs.integrate(cl, dt) || dt <= 0 || t+dt <= t) return false;
  t += dt;
  data = cl.get_data();
  return true;
}
"""
            dest.write_text(s)
            if suffix == ".cpp":
                sources.append(dest)
    compiler, libs = ["g++"], ["-lmpfr", "-lgmp"]
    env = os.environ.copy()
    if os.name == "nt":
        compiler = [next(BASE.glob("zig-*/zig.exe")), "c++", "-target", "x86_64-windows-gnu",
                    "-I", BASE / "ucrt64/include"]
        libs = [BASE / "ucrt64/lib" / f"lib{lib}.dll.a" for lib in ("mpfr", "gmp")]
        env.update(ZIG_GLOBAL_CACHE_DIR=str(BASE/"zigglobal"), ZIG_LOCAL_CACHE_DIR=str(BASE/"ziglocal"))
    if handoff:
        compiler.append("-DHANDOFF")
    subprocess.run([*compiler, "-O2", "-std=c++14", "-I", SRC/"mpfrc++", "-I", out,
                    HERE/"advance.cpp", *sources, *libs, "-o", exe], env=env, check=True)
    files = [*sources, *out.glob("*.h"), HERE/"advance.cpp", SRC/"mpfrc++/mpreal.h", exe]
    (out/"build.json").write_text(json.dumps(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, indent=2))
    print(exe)


if __name__ == "__main__":
    import sys
    build("--handoff" in sys.argv)
