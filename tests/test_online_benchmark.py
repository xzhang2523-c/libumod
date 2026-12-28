"""Check the paired final populations and evaluation counts."""
import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results"
PROBLEMS = {16: {"ZDT1", "ZDT2", "ZDT4", "RE21", "RE22"}, 24: {"DTLZ1", "DTLZ2", "DTLZ3"}}
METHODS = {"MOEA/D", "NSGA-III", "SMS-EMOA", "UMOD"}


def read(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def benchmark():
    groups = defaultdict(dict)
    for k, problems in PROBLEMS.items():
        ledger = read(REPORT / f"budget_K{k}.csv")
        assert {r["problem"] for r in ledger} == problems
        assert len(ledger) == len(problems) * len(METHODS) * 31
        for r in ledger:
            assert int(r["population"]) == k and 0 <= int(r["seed"]) < 31
            assert int(r["initial_fe"]) == k
            assert int(r["search_fe"]) == 40_000 - k
            assert int(r["solver_fe"]) == int(r["refinement_fe"]) == 40_000
            assert int(r["total_fe"]) == 80_000
            key = k, r["problem"], r["seed"]
            assert r["method"] not in groups[key]
            groups[key][r["method"]] = r["init_sha256"]
        final = read(REPORT / f"per_run_K{k}.csv")
        keys = ("problem", "method", "population", "seed")
        assert [[r[key] for key in keys] for r in final] == [[r[key] for key in keys] for r in ledger]
        for r in final:
            assert float(r["max_pf_error"]) <= .005
            assert float(r["min_distance"]) >= .001
    assert len(groups) == 8 * 31
    assert all(set(g) == METHODS and len(set(g.values())) == 1 for g in groups.values())
    print("All 248 paired settings have equal FE, identical starts and separated final solutions.")


if __name__ == "__main__":
    benchmark()
