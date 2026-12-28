"""Independent equations and normalized reference points for RE21 and RE22."""
import ast
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROBLEMS = ("RE21", "RE22")
# Independent reconstruction from the raw RE equations, before objective scaling.
RANGES = {
    "RE21": (
        [1.0, math.sqrt(2), math.sqrt(2), 1.0],
        [3.0] * 4,
        [1237.8414230005742, 0.002761423749158419],
        [2886.3695604236013, 0.039999999999998245],
    ),
    "RE22": (
        [0.2, 0.0, 0.0],
        [15.0, 20.0, 40.0],
        [5.88, 0.0],
        [361.262944647, 180.01547],
    ),
}


def read_catalogue():
    # Read the exact upstream catalogue, including its order for distance ties.
    path = ROOT / "vendor/libmoon/headless.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", None) == "RE22")
    for node in ast.walk(cls):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "attr", "") == "feasible_vals":
            return np.asarray(ast.literal_eval(node.value.args[0]))
    raise ValueError("Missing RE22 catalogue")


CATALOGUE = read_catalogue()


def raw_objectives(p, x):
    if p == "RE21":
        a, b, c, d = x.T
        volume = 200 * (2 * a + np.sqrt(2) * b + np.sqrt(c) + d)
        displacement = 0.01 * (2 / a + 2 * np.sqrt(2) / b - 2 * np.sqrt(2) / c + 2 / d)
        return np.column_stack((volume, displacement))
    a = CATALOGUE[np.abs(x[:, :1] - CATALOGUE[None, :]).argmin(axis=1)]
    b = np.maximum(x[:, 1], 1e-12)
    c = x[:, 2]
    cost = 29.4 * a + 0.6 * b * c
    violation = np.maximum(0, 180 - (a * c - 7.735 * (a * a / b))) + np.maximum(0, c / b - 4)
    return np.column_stack((cost, violation))


def normalize(problem, raw):
    low, high = map(np.asarray, RANGES[problem][2:])
    return (raw - low) / (high - low)


def reference(p):
    raw = np.loadtxt(DATA / "reference" / f"reference_points_{p}.dat")
    y = normalize(p, raw)
    assert y.shape == (1000, 2) and y.min() >= -1e-7 and y.max() <= 1 + 1e-7
    return np.clip(y, 0.0, 1.0)
