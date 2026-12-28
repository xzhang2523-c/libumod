"""Unit-box objectives for the two engineering designs, using pinned LibMOON classes."""

import numpy as np
import headless
from budget import engineering_bounds


class UnitBox:
    """Normalize before selection and fitting. Hold the scale fixed for all seeds."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        low, high = engineering_bounds(self.problem_name)
        np.testing.assert_array_equal(self.lbound, low)
        np.testing.assert_array_equal(self.ubound, high)
        self.evaluated = 0

    def _evaluate_numpy(self, x):
        # RE22 has 1/x2 terms. Use the positive limit numerically at the boundary.
        if self.problem_name == "RE22" and np.any(x[:, 1] < 1e-12):
            x = x.copy()
            x[:, 1] = np.maximum(x[:, 1], 1e-12)
        y = super()._evaluate_numpy(x)
        # LibMOON already applies (raw - ideal)/(nadir - ideal), then halves f1.
        y[:, 0] *= 2.0
        if not np.isfinite(y).all():
            raise ValueError("Non-finite objective value")
        self.evaluated += len(y)
        return np.clip(y, 0.0, 1.0)

class RE21(UnitBox, headless.RE21):
    pass


class RE22(UnitBox, headless.RE22):
    pass
