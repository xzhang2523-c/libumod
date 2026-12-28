"""Fixed Riesz energy design on the 3-objective unit simplex, independent of the solvers."""
import json
from pathlib import Path

import numpy as np

from budget import POPULATIONS

FILE = Path(__file__).with_name("simplex.json")
K = POPULATIONS[3]


def weights():
    w = np.array(json.loads(FILE.read_text()))
    assert w.shape == (K, 3) and np.all(w > 0.)
    np.testing.assert_allclose(w.sum(axis=1), 1., rtol=0., atol=1e-12)
    return w


if __name__ == "__main__":
    from pymoo.util.ref_dirs import get_reference_directions
    # A uniform contraction avoids division by zero in LibMOON's modified Tchebycheff.
    eps = 1e-4
    w = get_reference_directions("energy", 3, K, seed=0)
    FILE.write_text(json.dumps(((1-3*eps)*w + eps).tolist(), indent=2)+"\n")
