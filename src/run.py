"""Run the four methods with matched initial decisions and equal budgets."""
import argparse
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path

import torch
import baselines
import umod
import umod3d
from budget import B, DIMS, METHODS, SEEDS, groups, objectives, population
from refine import EXTRA, refine


def finish(r):
    p = r["problem"]
    objective = baselines.PROBLEMS[p](n_var=DIMS[p], n_obj=objectives(p))
    final = refine(objective, r["x"], r["f"], r["seed"])
    assert r["evaluations"] == B and final["refinement_evals"] == EXTRA
    if hasattr(objective, "evaluated"):
        assert objective.evaluated == EXTRA
    keys = ("problem", "method", "seed", "init_sha256", "batches")
    return dict(**{k: r[k] for k in keys}, refinement_batches=final["refinement_batches"],
                x=final["x"], f=final["f"])


def solve(key):
    p, method, seed = key
    if method == "UMOD":
        return finish(umod3d.solve(p, seed))
    return finish(baselines.solve(*key))


def run(problems, seeds, workers, device):
    size = population(problems[0])
    keys = [(p, m, s) for p in problems for m in METHODS for s in range(seeds)]
    data = {}
    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else nullcontext()
    with pool as executor:
        mapper = executor.map if executor else map
        for group in (("ZDT1", "ZDT2"), ("ZDT4",), ("RE21", "RE22")):
            batch = [(p, s) for p in group if p in problems for s in range(seeds)]
            if batch:
                for r in mapper(finish, umod.solve_batch(batch, device, mapper)):
                    data[r["problem"], "UMOD", r["seed"]] = r
        rest = [key for key in keys if key not in data]
        for key, record in zip(rest, mapper(solve, rest), strict=True):
            data[key] = record
    with Path(f"K{size}.jsonl").open("x", encoding="utf8") as output:
        for key in keys:
            print(json.dumps(data[key], separators=(",", ":"), allow_nan=False), file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=DIMS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    for problems in groups(args.problem).values():
        run(problems, args.seeds, args.workers, device)
