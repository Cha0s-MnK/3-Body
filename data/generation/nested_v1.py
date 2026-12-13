"""Candidate v1 design. No trajectory outcomes, solver runs or label selection."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from torch import float64
from torch.quasirandom import SobolEngine

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "data/manifests/nested_v1.csv"
STREAMS = {"train": (21301, 16), "validation": (21302, 10), "test": (21303, 12)}
LEVELS = (8, 10, 12, 14, 16)


def draw(seed, power):
    engine = SobolEngine(9, scramble=True, seed=seed)
    u = engine.draw_base2(power, dtype=float64).numpy()
    assert ((u > 0) & (u < 1)).all()
    return u


def states(u):
    # Same encounter frame as million_v1. G = total mass = initial a = 1.
    q = 0.05 * 20**u[:, 0]
    f = 0.05 * 40**u[:, 1]
    m = np.column_stack((np.ones(len(q)), q, f * (1 + q)))
    m /= m.sum(axis=1, keepdims=True)
    e = 0.99 * u[:, 2]
    mean, alpha, beta = 2 * np.pi * u[:, [3, 5, 6]].T
    c = 2 * u[:, 4] - 1
    s = np.sqrt(1 - c*c)
    # Monotone Kepler equation, including high eccentricities.
    lo, hi = np.zeros(len(u)), np.full(len(u), 2*np.pi)
    for _ in range(56):
        E = (lo + hi) / 2
        left = E - e * np.sin(E) < mean
        lo, hi = np.where(left, E, lo), np.where(left, hi, E)
    np.testing.assert_allclose(E - e*np.sin(E), mean, atol=3e-15, rtol=0)
    r = 1 - e*np.cos(E)
    mu = m[:, 0] + m[:, 1]
    vr = np.sqrt(mu) * e*np.sin(E) / r
    vt = np.sqrt(mu*(1-e*e)) / r
    w = np.c_[vr, vt*np.cos(alpha), vt*np.sin(alpha)]
    n = np.c_[c, s, np.zeros(len(u))]
    tau = np.c_[-s*np.cos(beta), c*np.cos(beta), np.sin(beta)]
    z, inward = 3*u[:, 7], u[:, 8]
    v = np.sqrt(2*z/5)[:, None] * (
        -inward[:, None]*n + np.sqrt(1-inward**2)[:, None]*tau)
    x = np.c_[m, r, 5*n[:, :2], w, v]
    assert np.isfinite(x).all() and ((v*n).sum(1) < 0).all()
    np.testing.assert_allclose(m.sum(1), 1, rtol=0, atol=1e-15)
    np.testing.assert_allclose(2/r - (w*w).sum(1)/mu, 1, rtol=0, atol=1e-11)
    np.testing.assert_allclose((v*v).sum(1)/2-0.2, (z-1)/5, rtol=0, atol=1e-15)
    return x


def embedding(u):
    # Periodic coordinates use chord distance. Each of the 9 terms is <= 1.
    angles = 2*np.pi*u[:, [3, 5, 6]]
    return np.c_[u[:, [0, 1, 2, 4, 7, 8]], np.sin(angles)/2, np.cos(angles)/2]


def coverage(u):
    # Auxiliary probes only, never validation or test data.
    p = embedding(draw(21304, 10))
    a = embedding(u)
    best = np.full(len(p), np.inf)
    start = 0
    for level in LEVELS:
        end = 2**level
        for i in range(start, end, 1024):
            b = a[i:min(i+1024, end)]
            d2 = (p*p).sum(1)[:, None] + (b*b).sum(1) - 2*(p @ b.T)
            best = np.minimum(best, d2.min(1))
        yield np.quantile(np.sqrt(np.maximum(best, 0)), [.5, .95])
        start = end


def main(save):
    streams = {key: draw(*params) for key, params in STREAMS.items()}
    samples = {key: states(u) for key, u in streams.items()}
    full = np.vstack(list(samples.values()))
    assert len(np.unique(np.rint(full*1e9).astype("i8"), axis=0)) == len(full)
    distances = iter(coverage(streams["train"]))
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(["split", "seed", "n", "outer_negative", "outer_positive",
                  "probe_d50", "probe_d95", "x12_rounded9_sha256"])
    for key, (seed, power) in STREAMS.items():
        for level in LEVELS if key == "train" else [power]:
            size = 2**level
            u = streams[key][:size]
            np.testing.assert_array_equal(draw(seed, level), u)
            x = samples[key][:size]
            eps = (x[:, 9:]**2).sum(1)/2 - .2
            assert not (eps == 0).any()
            digest = hashlib.sha256(np.rint(x*1e9).astype("<i8").tobytes()).hexdigest()
            stats = [f"{a:.6f}" for a in next(distances)] if key == "train" else ["", ""]
            out.writerow([key, seed, size, (eps < 0).sum(), (eps > 0).sum(), *stats, digest])
    if save:
        folder = ROOT / "local/nested_v1"
        folder.mkdir(exist_ok=True)
        for key in streams:
            np.savez(folder / f"{key}.npz", u=streams[key], x=samples[key])
        REPORT.write_text(buf.getvalue(), encoding="utf8", newline="\n")
    else:
        assert buf.getvalue() == REPORT.read_text(encoding="utf8")
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="write candidate states and report")
    main(parser.parse_args().save)
