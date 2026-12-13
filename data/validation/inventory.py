"""Rebuild the six-campaign inventory from local arrays without integrating."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "generation"))
from freeze_v2 import History, generate, SEED
from audit_endpoints import Load

LOCAL = Path("local")
REPORT = HERE / "inventory.csv"
COLUMNS = ("campaign", "inputs", "exits", "without_exit", "brutus_checked",
           "brutus_confirmed", "refined_training", "steps", "steps_without_exit")


def inventory():
    keys = set()
    rows = []

    def register(x):
        assert x.shape == (len(x), 12) and np.isfinite(x).all()
        before = len(keys)
        keys.update(row.tobytes() for row in np.rint(x * 1e9).astype("<i8"))
        assert len(keys) == before + len(x), "Duplicate initial state within or across batches"
        return len(x)

    def record(name, n, exits, checked=0, confirmed=0, training=0, steps="", missed=""):
        assert 0 <= exits <= n and 0 <= confirmed <= checked <= n
        rows.append([name, n, exits, n - exits, checked, confirmed, training, steps, missed])

    uid, _, _, _, _, _, train, val, test = Load()
    n = register(np.array(list(History()[0])))
    record("legacy", n, len(uid), n, len(uid), train.sum())

    with np.load(LOCAL / "gpu_pilot.npz") as d:
        record("pilot", register(d["x"]), (d["k"] >= 0).sum())

    refined = LOCAL / "eta00625"
    n = exits = steps = missed = 0
    training_ids = []
    for block in range(16):
        file = f"block_{block:02d}.npz"
        with np.load(LOCAL / "million_v1" / file) as d, np.load(refined / file) as r:
            x = d["x"]
            n += register(x)
            hit = d["k"] >= 0
            exits += hit.sum()
            steps += d["steps"].sum()
            missed += d["steps"][~hit].sum()
            ids = r["row"]
            np.testing.assert_array_equal(ids, np.flatnonzero(d["keep"]))
            np.testing.assert_array_equal(r["x"], x[ids])
            k = r["k"]
            for j in np.flatnonzero(k < 0):
                retry = refined / f"retry_{block}_{ids[j]}.npz"
                if retry.exists():
                    with np.load(retry) as rep:
                        k[j] = rep["k"][0]
            keep = ids[k >= 0]
            training_ids.append(np.column_stack((np.full(len(keep), block), keep)))

    training_ids = np.vstack(training_ids)
    with np.load(refined / "prepared.npz") as d:
        np.testing.assert_array_equal(training_ids, d["gpu_ids"])
        np.testing.assert_array_equal(d["uid"], uid[val | test])
        assert len(d["k"]) - len(d["split"]) == len(training_ids) + train.sum()
    with (HERE.parents[1] / "experiments/refined_rows.csv").open() as f:
        audit = list(csv.DictReader(f))
    checks = {(int(r["block"]), int(r["row"])): int(r["converged"]) for r in audit}
    assert len(checks) == len(audit)
    valid = {key for key, ok in checks.items() if ok}
    with np.load(refined / "brutus_reference.npz") as d:
        assert valid == set(map(tuple, d["ids"])) and (d["k"] >= 0).all()
    record("million_v1", n, exits, len(checks), len(valid), len(training_ids), steps, missed)

    with np.load(LOCAL / "blind/reference.npz") as d:
        n = register(d["x"])
        hits = (d["k"] >= 0).sum()
        record("blind", n, hits, n, hits)

    folder = LOCAL / "select"
    x = np.load(folder / "inputs.npy", mmap_mode="r")
    n = register(x)
    y = np.load(folder / "outputs_full.npy", mmap_mode="r")
    assert y.shape == (n, 14)
    checks = {}
    for group in ("population", "trusted", "rank_ref", "census_ref", "exchange_ref"):
        with np.load(folder / f"{group}.npz") as d:
            ids = d["ids"]
            assert ((ids >= 0) & (ids < n)).all()
            if "x" in d:
                np.testing.assert_array_equal(x[ids], d["x"])
            for i, k in zip(ids, d["k"], strict=True):
                assert checks.setdefault(i, k) == k
    record("select", n, (y[:, 0] >= 0).sum(), len(checks), sum(k >= 0 for k in checks.values()))

    folder = LOCAL / "law"
    x = np.load(folder / "x.npy")
    n = register(x)
    with np.load(folder / "brutus.npz") as d, np.load(folder / "out_fine.npz") as a:
        checked = len(d["k"])
        np.testing.assert_array_equal(x[:checked], d["x"])
        hit = a["out"][:, 0] >= 0
        assert hit.shape == a["steps"].shape == (n,)
        record("law", n, hit.sum(), checked, (d["k"] >= 0).sum(), 0,
               a["steps"].sum(), a["steps"][~hit].sum())

    assert sum(row[1] for row in rows) == len(keys)
    # Check the frozen design for overlap without counting it as integrated.
    register(np.array([generate(SEED, i)["x12"] for i in range(8000)]))
    return [list(COLUMNS)] + [list(map(str, row)) for row in rows]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="replace the published table")
    args = parser.parse_args()
    result = inventory()
    if args.write:
        with REPORT.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(result)
    else:
        with REPORT.open(newline="") as f:
            assert result == list(csv.reader(f)), "Inventory differs from published table"
    for i in range(1, 7):
        print(COLUMNS[i], sum(int(row[i]) for row in result[1:]))
