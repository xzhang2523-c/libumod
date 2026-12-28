"""Bounded multistart coordinate search using only paid black-box observations."""
import numpy as np

SAMPLES = 240
BASINS = 12
STEPS = 26
PER_AXIS = SAMPLES + BASINS*(STEPS+2)


def locate(evaluate, anchor, lower, upper, rng):
    """Return one trial coordinate per axis. Callers must score every transfer.

    A single anchor lets us compare objective norms as a function of one
    variable. Use independent draws, bracket local minima, then contract the
    brackets in parallel. The bounds define a domain, never a target.
    """
    d = len(anchor)
    axes = np.arange(d)[:, None]

    def cost(values):
        z = np.broadcast_to(anchor, (*values.shape, d)).copy()
        z[axes, np.arange(values.shape[1]), axes] = values
        y = evaluate(z.reshape(-1, d)).reshape(d, values.shape[1], -1)
        return np.sum(y*y, axis=-1)

    draws = np.sort(rng.uniform(lower[:, None], upper[:, None], (d, SAMPLES)), axis=1)
    scores = cost(draws)
    padded = np.pad(scores, ((0,0), (1,1)), constant_values=np.inf)
    minima = (scores <= padded[:, :-2]) & (scores <= padded[:, 2:])
    # Pad with distinct low-cost samples when fewer local minima are visible.
    order = np.lexsort((scores, ~minima), axis=1)[:, :BASINS]
    knots = np.column_stack((lower, draws, upper))
    lo, hi = knots[axes, order], knots[axes, order+2]
    best = draws[axes, order]
    value = scores[axes, order]
    ratio = (np.sqrt(5.)-1.)/2
    left, right = hi-ratio*(hi-lo), lo+ratio*(hi-lo)
    f_left, f_right = cost(left), cost(right)
    for _ in range(STEPS):
        take_left = f_left <= f_right
        lo, hi = np.where(take_left, lo, left), np.where(take_left, right, hi)
        trial = np.where(take_left, hi-ratio*(hi-lo), lo+ratio*(hi-lo))
        val = cost(trial)
        left, right = np.where(take_left, trial, right), np.where(take_left, left, trial)
        f_left, f_right = np.where(take_left, val, f_right), np.where(take_left, f_left, val)
    for v, loss in ((left, f_left), (right, f_right)):
        best = np.where(loss < value, v, best)
        value = np.minimum(value, loss)
    return best[np.arange(d), value.argmin(axis=1)]
