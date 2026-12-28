"""Rebuild tables, figures or solver outputs without changing the tracked results."""

import argparse
import csv
import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

from src.budget import DIMS, POPULATIONS, SEEDS

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
BUILD = ROOT / "build"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ENGINE = ROOT / "vendor/libmoon"


def run(script, cwd, *args, engine=ENGINE, **env):
    cwd.mkdir(parents=True, exist_ok=True)
    local = os.environ.copy()
    local.update(
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(BUILD / "matplotlib"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                [
                    SRC,
                    engine,
                    *filter(None, local.get("PYTHONPATH", "").split(os.pathsep)),
                ],
            )
        ),
    )
    local.pop("PYTHONOPTIMIZE", None)
    local.update({key: str(value) for key, value in env.items()})
    subprocess.run(
        [sys.executable, "-Bu", str(script), *map(str, args)], cwd=cwd, env=local, check=True
    )


def check_files():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected contents of {name}")
    print(f"Checked {len(lines)} tracked data, result and upstream files.", flush=True)


def compare(path: Path):
    with (RESULTS / path.name).open(newline="", encoding="utf-8") as ref, path.open(
        newline="", encoding="utf-8"
    ) as actual:
        rows = zip(csv.reader(ref), csv.reader(actual), strict=True)
        for i, (a, b) in enumerate(rows, 1):
            for j, (left, right) in enumerate(zip(a, b, strict=True), 1):
                if left == right:
                    continue
                try:
                    if math.isclose(float(left), float(right), abs_tol=1e-10, rel_tol=1e-9):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{path.name} row {i}, column {j}: {left} vs {right}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "report", "run"):
        sub = tasks.add_parser(command)
        sub.add_argument("--pymoo", action="store_true", help="Check HV and minimum distance independently")
        if command == "run":
            sub.add_argument("--workers", type=int, default=1)
            sub.add_argument("--problem", choices=DIMS)
            sub.add_argument("--seeds", type=int, choices=range(1, SEEDS + 1), default=SEEDS, metavar="N")
            sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the numerical checks.")
    fresh = args.command == "run"
    flags = []
    source, output = DATA, BUILD / "report"
    if fresh:
        from tempfile import mkdtemp
        if args.workers < 1:
            parser.error("--workers must be positive")
        if args.problem:
            flags += ["--problem", args.problem]
        flags += ["--seeds", args.seeds]
        BUILD.mkdir(exist_ok=True)
        output = Path(mkdtemp(prefix="run-", dir=BUILD))
        source = output / "data"
    else:
        check_files()
    if fresh:
        run(SRC / "run.py", source, *flags, "--workers", args.workers, "--device", args.device)
    run(SRC / "score.py", output, source, *flags, *(["--pymoo"] if args.pymoo else []))
    if not fresh:
        tables = ("budget", "per_run", "fronts", "summary")
        for size in POPULATIONS.values():
            for name in tables:
                compare(output / f"{name}_K{size}.csv")
        print(f"All {len(tables) * len(POPULATIONS)} tables verified.")
    if args.command == "report" or (fresh and args.problem is None and args.seeds == SEEDS):
        run(SRC / "report.py", output)
    print(output)


if __name__ == "__main__":
    main()
