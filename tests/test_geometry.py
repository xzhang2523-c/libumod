"""Analytic checks independent of the experimental results."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from budget import POPULATIONS, directions
from geometry import hv, radius2, radius3

P = np.array([[0.0, 1.0], [1.0, 0.0]])
r = (np.sqrt(5) - 1) / 2
for name in ["ZDT1", "ZDT2", "ZDT4"]:
    value, at = radius2(name, P)
    np.testing.assert_allclose(value, np.hypot(r, 1 - r), atol=3e-10, rtol=0)
    np.testing.assert_allclose(at, r * r if name != "ZDT2" else r, atol=5e-10, rtol=0)
for name, scale, rexp, vexp in [
    ("DTLZ1", 0.5, np.sqrt(1.0 / 6), 1 / 6),
    ("DTLZ2", 1.0, np.sqrt(2 - 2 / np.sqrt(3)), 1 / np.sqrt(3)),
]:
    sites = scale * np.eye(3)
    value, at = radius3(name, np.vstack([sites, sites]))
    np.testing.assert_allclose(value, rexp, atol=1e-12)
    np.testing.assert_allclose(at, vexp, atol=1e-12)
f = np.array(
    [[0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0.5, 0], [2, 0, 0], [0.7, 0.9, 0.9]]
)
assert hv(f) == 0.5 and hv(f[:, :2]) == 0.75
for m in (2, 3):
    w = directions(m)
    assert w.shape == (POPULATIONS[m], m) and (w > 0).all()
    np.testing.assert_allclose(np.linalg.norm(w, ord=2 if m == 2 else 1, axis=1), 1.0, atol=1e-12)
print("Analytic geometry, duplicate handling, reference directions OK for both objective counts.")
