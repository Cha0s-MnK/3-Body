"""Measure selection by exit time and cost. No integrations or model fitting."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data/validation"))
from audit_endpoints import Com
from budget_rk import Energy

LOCAL = ROOT / "local"
OUT = ROOT / "experiments"


def negative_energy(x):
    z = np.zeros((len(x), 1))
    m = x[:, :3]
    s = Com(m, np.c_[x[:, 3], z, z, x[:, 6:9]], np.c_[x[:, 4:6], z, x[:, 9:]])
    energy = Energy(s, m)
    assert np.isfinite(energy).all()
    return energy < 0


def periods(x, t):
    return t * np.sqrt(1 - x[:, 2]) / (2 * np.pi)


def first_campaign():
    pieces = []
    for i in range(16):
        name = f"block_{i:02d}.npz"
        with np.load(LOCAL / "million_v1" / name) as d, np.load(LOCAL / "eta00625" / name) as r:
            x = d["x"]
            ids = r["row"]
            np.testing.assert_array_equal(ids, np.flatnonzero(d["keep"]))
            np.testing.assert_array_equal(x[ids], r["x"])
            k, t = r["k"], r["t"]
            for j in np.flatnonzero(k < 0):
                path = LOCAL / "eta00625" / f"retry_{i}_{ids[j]}.npz"
                if path.exists():
                    with np.load(path) as rep:
                        k[j], t[j] = rep["k"][0], rep["t"][0]
            refined = np.full(len(x), np.nan)
            refined[ids] = np.where(k >= 0, periods(x[ids], t), np.nan)
            pieces.append((negative_energy(x), d["k"] >= 0, periods(x, d["t"]),
                           d["steps"], refined))
    return tuple(np.concatenate(a) for a in zip(*pieces))


def groups(hit, t, steps, limit):
    assert np.isfinite(t[hit]).all() and (t[hit] > 0).all()
    assert (steps <= limit).all()
    return {
        "exit_lt10": hit & (t < 10),
        "exit_10_30": hit & (t >= 10) & (t < 30),
        "exit_ge30": hit & (t >= 30),
        "missing_at_step_cap": ~hit & (steps == limit),
        "missing_below_step_cap": ~hit & (steps < limit),
    }


def main():
    neg, hit, t, steps, refined = first_campaign()
    rows = []
    def summarize(name, neg, hit, t, steps, cap, selected=None):
        bins = groups(hit, t, steps, cap)
        assert np.all(sum(bins.values()) == 1)
        for label, mask in bins.items():
            rows.append([name, label, mask.sum(), neg[mask].sum(), steps[mask].sum(),
                         "" if selected is None else np.isfinite(selected[mask]).sum()])

    summarize("million_v1", neg, hit, t, steps, 8192, refined)
    with np.load(LOCAL / "law/out_fine.npz") as d:
        y = d["out"]
        summarize("law_fine", negative_energy(np.load(LOCAL / "law/x.npy")),
                  y[:, 0] >= 0, y[:, 1], d["steps"], 262144)
    with (OUT / "duration_cost.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["campaign", "group", "n", "negative_E0", "steps", "in_refined_training"])
        w.writerows(rows)

    with np.load(LOCAL / "eta00625/prepared.npz") as d:
        t_eval = d["t"]
        iid = d["split"] == 1
        assert len(d["gpu_ids"]) == np.isfinite(refined).sum()
    with (LOCAL / "moe/cases.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["model"] == "moe" and r["split"] == "1"]
    with (OUT / "duration_moe.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["min_P0", "max_P0_exclusive", "refined_GPU_train", "iid_test",
                    "strict_42", "strict_73", "strict_104"])
        for lo, hi in [(0, 10), (10, 30), (30, np.inf)]:
            test = iid & (t_eval >= lo) & (t_eval < hi)
            scores = []
            for seed in ("42", "73", "104"):
                scored = {int(r["row"]): int(r["strict"]) for r in cases if r["seed"] == seed}
                assert set(scored) == set(np.flatnonzero(iid))
                scores.append(sum(scored[i] for i in np.flatnonzero(test)))
            w.writerow([lo, hi, ((refined >= lo) & (refined < hi)).sum(), test.sum(), *scores])


if __name__ == "__main__":
    main()
