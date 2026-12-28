"""Analytic proximity checks, paired FE accounting."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geometry import curve
from score import pf_error
from refine import GAP, closest, refine, unit

for name in ("ZDT1", "ZDT2", "ZDT4"):
    np.testing.assert_allclose(pf_error(name, curve(name, np.linspace(0, 1, 101))), 0, atol=1e-12)
    np.testing.assert_allclose(pf_error(name, np.array([[0., 1.2]])), .2, atol=1e-12)
np.testing.assert_allclose(pf_error("DTLZ1", np.array([[.5, 0., 0.], [.6, 0., 0.], [.2, .2, .2]])),
                           [0, .1, .1 / np.sqrt(3)], atol=1e-12)
for name in ("DTLZ2", "DTLZ3"):
    np.testing.assert_allclose(pf_error(name, np.array([[.6, .8, 0.], [0., 1.1, 0.]])),
                               [0, .1], atol=1e-12)


class Toy:
    lbound = np.zeros(3)
    ubound = np.ones(3)
    count = 0

    def __call__(self, x):
        assert ((self.lbound <= x) & (x <= self.ubound)).all()
        self.count += len(x)
        return np.column_stack((x[:, 0] + x[:, 2], 1 - x[:, 0] + x[:, 1]))


model = Toy()
x = np.random.default_rng(5).random((16, 3))
f = model(x)
model.count = 0
after = refine(model, x, f, 5)
assert model.count == after["refinement_evals"] == 40_000
assert np.all(after["f"] <= f)
np.testing.assert_array_equal(model(np.asarray(after["x"])), after["f"])


class Cone(Toy):
    def __call__(self, x):
        self.count += len(x)
        theta = x[:, 0] * np.pi/2
        return (1 + x[:, 2:]) * np.c_[np.cos(theta), np.sin(theta), np.zeros(len(x))]


# Same direction, different radii. Only a live trade-off can prevent collapse.
model = Cone()
x = np.array([[.5, 0., .2], [.5, 0., .7], [0., 0., .3]])
f = model(x)
assert closest(f)[0] > GAP and closest(unit(f))[0] < GAP
model.count = 0
result = refine(model, x, f, 4, extra=1201)
assert model.count == 1201 and len(result["direction_moves"]) == 1
assert result["direction_moves"][0]["batch_end"] <= 81
assert closest(np.asarray(result["f"]))[0] >= GAP

print("Front distances and shared budgets verified.")
