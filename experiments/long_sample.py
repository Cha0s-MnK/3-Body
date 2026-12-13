"""Freeze nested development samples for long integrations. Writes no labels."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from duration_cost import ROOT, LOCAL, OUT, groups, periods

QUOTAS = {"exit_lt10": 256, "exit_10_30": 512, "exit_ge30": 1024,
          "missing_at_step_cap": 1280, "missing_below_step_cap": 1024}
SEED = 2026121309


def main():
    with (OUT / "million_audit.csv").open() as f:
        sources = list(csv.DictReader(f))
    assert len(sources) == 16
    pools = {key: [] for key in QUOTAS}
    for i, row in enumerate(sources):
        path = LOCAL / "million_v1" / f"block_{i:02d}.npz"
        assert int(row["block"]) == i
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with np.load(path) as d:
            bins = groups(d["k"] >= 0, periods(d["x"], d["t"]), d["steps"], 8192)
            for label, mask in bins.items():
                pools[label].append(np.flatnonzero(mask) + i * 65536)

    folder = LOCAL / "long_exit"
    folder.mkdir(exist_ok=True)
    result = []
    seen = set()
    for j, (label, quota) in enumerate(QUOTAS.items()):
        population = np.concatenate(pools[label])
        rng = np.random.Generator(np.random.PCG64([SEED, j]))
        selection = rng.permutation(population)[:16 * quota]
        for rank, idx in enumerate(selection):
            assert idx not in seen
            seen.add(idx)
            block, row = divmod(int(idx), 65536)
            result.append([block, row, label, rank, int(rank < quota), len(population)])
    assert len(seen) == 65536 and sum(r[4] for r in result) == 4096
    path = folder / "development.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["block", "row", "old_group", "rank", "pilot", "pool_n"])
        writer.writerows(result)
    print(path.relative_to(ROOT), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
