"""Recompute all objectives, FE totals, front errors and metrics from final solutions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import geometry
import reference
from budget import B, DIMS, METHODS, SEEDS, groups, initial, objectives, population, signature
from refine import EXTRA

TOL = 0.005
METRICS = ("min_distance", "distance_sd", "radius", "HV")


def pf_error(p, f, ref=None):
    """Distance FROM each attained vector TO the front (reverse of coverage)."""
    if p.startswith("RE"):
        return np.linalg.norm(f[:, None] - ref, axis=2).min(axis=1)
    if p == "DTLZ1":
        # Euclidean projection for measurement only, including edges of the simplex.
        u = np.sort(f, axis=1)[:, ::-1]
        offset = ((np.cumsum(u, axis=1) - .5) / np.arange(1, 4)).max(axis=1)
        return np.linalg.norm(f - np.maximum(f - offset[:, None], 0), axis=1)
    if p in ("DTLZ2", "DTLZ3"):
        return np.abs(np.linalg.norm(f, axis=1) - 1)
    # Convert both curves to (t^2, 1-t) by reflecting ZDT2 about (1/2,1/2).
    # The only possible interior minimum lies on the increasing branch of
    # 2t^3 + (1-2x)t + y - 1. Compare that branch and both endpoints.
    x, y = (1 - f[:, ::-1] if p == "ZDT2" else f).T
    lo = np.sqrt(np.maximum(0, (2*x-1)/6))
    hi = np.ones_like(lo)
    for _ in range(54):
        t = (lo + hi) / 2
        neg = 2*t**3 + (1-2*x)*t + y-1 < 0
        lo, hi = np.where(neg, t, lo), np.where(neg, hi, t)
    return np.minimum.reduce([np.hypot(t*t-x, 1-t-y), np.hypot(x, 1-y), np.hypot(1-x, y)])


def evaluate_formula(p, x):
    # Audit only, no values fed back into any solver.
    a = x[:, 0]
    if p.startswith("Z"):
        g = 1 + 9 * x[:, 1:].mean(1)
        if p == "ZDT4":
            u = x[:, 1:]
            g = 1 + (u * u + 20 * np.sin(2 * np.pi * u) ** 2).sum(1)
        b = g - a * a / g if p == "ZDT2" else g - np.sqrt(a * g)
        return np.c_[a, b]
    b = x[:, 1]
    t = x[:, 2:] - 0.5
    if p == "DTLZ1":
        g = 100 * (t.shape[1] + (t * t - np.cos(20 * np.pi * t)).sum(1))
        return 0.5 * (1 + g[:, None]) * np.c_[a * b, a * (1 - b), 1 - a]
    g = (t * t).sum(1)
    if p == "DTLZ3":
        g = 100 * (t.shape[1] + (t * t - np.cos(20 * np.pi * t)).sum(1))
    c = np.cos(a * np.pi / 2)
    return (1 + g[:, None]) * np.c_[
        c * np.cos(b * np.pi / 2), c * np.sin(b * np.pi / 2), np.sin(a * np.pi / 2)
    ]


def check(r):
    p, seed = r["problem"], r["seed"]
    assert r["init_sha256"] == signature(initial(p, seed))
    for key, total in (("batches", B), ("refinement_batches", EXTRA)):
        assert all(int(n) > 0 and count > 0 for n, count in r[key].items())
        assert sum(int(n) * count for n, count in r[key].items()) == total
    x, f = np.asarray(r["x"]), np.asarray(r["f"])
    size = population(p)
    assert x.shape == (size, DIMS[p]) and f.shape == (size, objectives(p))
    assert np.isfinite(f).all() and np.isfinite(x).all()
    if p in reference.PROBLEMS:
        low, high = reference.RANGES[p][:2]
        expected = np.clip(reference.normalize(p, reference.raw_objectives(p, x)), 0, 1)
    else:
        low, high = np.zeros(DIMS[p]), np.ones(DIMS[p])
        if p == "ZDT4":
            low[1:], high[1:] = -5, 5
        expected = evaluate_formula(p, x)
    assert ((low <= x) & (x <= high)).all()
    np.testing.assert_allclose(expected, f, rtol=1e-12, atol=1e-12)


def measure(p, f, ref, cross_check):
    order = np.argsort(f[:, 0], kind="stable")
    y = f[order]
    distance = np.linalg.norm(y[:, None] - y, axis=2)
    np.fill_diagonal(distance, np.inf)
    a, b = np.unravel_index(distance.argmin(), distance.shape)
    adjacent = np.diag(distance, 1) if y.shape[1] == 2 else distance.min(axis=1)
    dominated = ((y[:, None] <= y).all(axis=2) & (y[:, None] < y).any(axis=2)).any(axis=0)
    if ref is not None:
        nearest = geometry.dist(y, ref)
        radius, worst = nearest.max(), ref[nearest.argmax()]
    elif y.shape[1] == 2:
        radius, worst = geometry.radius2(p, y)
    else:
        radius, worst = geometry.radius3(p, y)
    err = pf_error(p, y, ref)
    hv = geometry.hv(y)
    if cross_check:
        from pymoo.indicators.hv import HV
        from scipy.spatial.distance import pdist
        assert abs(HV(ref_point=np.ones(y.shape[1]))(y) - hv) < 1e-11
        assert abs(pdist(y).min() - distance[a,b]) < 1e-12
    metrics = dict(min_distance=distance[a,b], distance_sd=adjacent.std(), radius=radius, HV=hv,
                   max_pf_error=err.max(), mean_pf_error=err.mean(), passed=int(err.max() <= TOL),
                   distinct=len(np.unique(y, axis=0)), nondominated=int((~dominated).sum()),
                   closest_i=a+1, closest_j=b+1, worst_f1=worst[0], worst_f2=worst[1],
                   worst_f3=worst[2] if len(worst) == 3 else "")
    points = [dict(point=i+1, slot=idx+1, f1=v[0], f2=v[1], f3=v[2] if len(v)==3 else "",
                   nondominated=int(not dominated[i]), pf_error=err[i])
              for i,(idx,v) in enumerate(zip(order,y))]
    return metrics, points


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(folder, cross_check, size, problems, seeds):
    path = folder / f"K{size}.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    keys = [(p, m, s) for p in problems for m in METHODS for s in range(seeds)]
    assert [(r["problem"], r["method"], r["seed"]) for r in rows] == keys
    refs = {p: reference.reference(p) for p in reference.PROBLEMS}
    ledger, individual, points, summary = [], [], [], []
    groups = {}
    for r in rows:
        check(r)
        p, m = r["problem"], r["method"]
        key = dict(problem=p, method=m, population=size, seed=r["seed"])
        ledger.append(dict(**key, init_sha256=r["init_sha256"], initial_fe=size, search_fe=B-size,
                           solver_fe=B, solver_calls=sum(r["batches"].values()),
                           refinement_fe=EXTRA, refinement_calls=sum(r["refinement_batches"].values()),
                           total_fe=B+EXTRA))
        metrics, front = measure(p, np.asarray(r["f"]), refs.get(p), cross_check)
        row = dict(**key, fe=B+EXTRA, **metrics)
        individual.append(row)
        groups.setdefault((p, m), []).append(row)
        points.extend(dict(**key, **q) for q in front)
    for (p, m), group in groups.items():
        item = dict(problem=p, method=m, population=size, seeds=seeds, evals_per_run=B+EXTRA)
        for metric in METRICS:
            vals = np.array([r[metric] for r in group])
            item[metric+"_mean"], item[metric+"_sd"] = vals.mean(), vals.std(ddof=0)
        item.update(passed=sum(r["passed"] for r in group),
                    max_pf_error=max(r["max_pf_error"] for r in group),
                    duplicate_runs=sum(r["distinct"] < size for r in group),
                    dominated_runs=sum(r["nondominated"] < size for r in group))
        summary.append(item)
    for name, table in [("budget", ledger), ("per_run", individual),
                        ("fronts", points), ("summary", summary)]:
        save(Path(f"{name}_K{size}.csv"), table)
    passed = sum(r["passed"] for r in individual)
    print(f"K={size}  {len(rows)} runs  {B+EXTRA} FE each  {passed} passed the PF check", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--pymoo", action="store_true")
    parser.add_argument("--problem", choices=DIMS)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    args = parser.parse_args()
    for size, problems in groups(args.problem).items():
        evaluate(args.folder, args.pymoo, size, problems, args.seeds)
