"""Exercise the line search without any DTLZ formulas or fixed optimal coordinate."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from basin_search import PER_AXIS, locate


def numerical():
    lower = np.array([-2., .3, -41., 10.])
    upper = np.array([1., 3., 18., 13.])
    width = upper-lower
    anchor = lower+.14*width
    for seed in range(24):
        rng = np.random.default_rng(seed)
        # Multiple narrow basins, different locations and arbitrary variable ranges.
        target = rng.uniform(.06, .94, len(width))
        count = 0

        def evaluate(x):
            nonlocal count
            count += len(x)
            assert np.all((lower <= x) & (x <= upper))
            assert np.all(x != (lower+upper)/2)
            assert np.all((x != anchor).sum(axis=1) == 1)
            delta = (x-lower)/width-target
            loss = (delta**2 + np.sin(8.2*np.pi*delta)**2).sum(axis=1)
            return np.column_stack([1+loss, 3+2*loss])

        point = locate(evaluate, anchor, lower, upper, rng)
        assert count == PER_AXIS*len(anchor)
        np.testing.assert_allclose((point-lower)/width, target, rtol=0, atol=2e-7)


if __name__ == "__main__":
    numerical()
