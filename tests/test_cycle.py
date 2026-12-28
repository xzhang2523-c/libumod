"""Check the surrogate gradient, slot guard and paired simplex design."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import umod3d as cycle


def numerical():
    rng = np.random.default_rng(327)
    k = cycle.K
    w = cycle.unit(rng.uniform(.1, 1, (k,3)))
    a = np.array([[1., .3, -.1], [.3, 1.7, .1], [-.1, .1, 1.3]])
    f = cycle.predict(w, a)
    np.testing.assert_allclose(cycle.predict(w, cycle.fit(f)), f, atol=2e-6)
    direction = rng.normal(size=w.shape)
    def soft(q):
        y = cycle.predict(q, a)
        d = cycle.norm(y[cycle.I]-y[cycle.J])
        return -.08*np.log(np.exp(-d/.08).sum())
    eps = 1e-6
    fd = (soft(w+eps*direction)-soft(w-eps*direction))/(2*eps)
    np.testing.assert_allclose(fd, (cycle.ascent(w, a, .08)*direction).sum(), atol=1e-7)
    # Two children request the same ray in the same batch. The second write must fail.
    x = np.eye(3)
    z = np.zeros((2,1,3))
    y = np.array([[[.2, .2, .2]], [[.3, .3, .3]]])
    w = cycle.unit(np.ones((3,3)))
    f = np.eye(3)
    log = dict(attempts=0, writes=0, rejected=0, exact_rejected=0, direction_rejections=0,
               min_direction_gap=np.inf, min_accepted_gap=np.inf, duplicate_writes=0)
    cycle.accept(x, f, w, z, y, log)
    assert log["attempts"] == 2 and log["writes"] == log["direction_rejections"] == 1
    assert log["duplicate_writes"] == 0 and log["exact_rejected"] == 0


if __name__ == "__main__":
    numerical()
