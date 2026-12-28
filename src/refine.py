"""Equal-budget derivative-free refinement. No reference fronts or PF formulas here."""
from collections import Counter
from itertools import combinations

import numpy as np

from basin_search import PER_AXIS, locate
from budget import GAP

EXTRA = 40_000


def closest(f):
    i, j = np.triu_indices(len(f), 1)
    gaps = np.linalg.norm(f[i] - f[j], axis=1)
    t = gaps.argmin()
    return float(gaps[t]), int(i[t]), int(j[t])


def unit(f):
    length = np.linalg.norm(f, axis=-1, keepdims=True)
    return f / np.where(length > 0, length, 1.)


def diversify(x, f, z, y, fe, log, scale):
    """During coordinate search only, try a trade-off on a crowded direction.

    Inspect this coordinate's already charged proposals before the next poll.
    """
    radius = np.linalg.norm(f, axis=1)
    dirs = unit(f)
    # Prefer moving the outer point. Test each slot at most once per poll.
    for i in np.argsort(-radius, kind="stable"):
        other = np.arange(len(f)) != i
        gap = np.linalg.norm(dirs[other] - dirs[i], axis=1).min()
        if gap * scale >= GAP:
            continue
        proposals = unit(y[i])
        space = np.linalg.norm(proposals[:, None] - dirs[other], axis=-1).min(axis=1)
        ok = ((space * scale >= GAP) & (np.linalg.norm(y[i], axis=1) <= radius[i] + 1e-12)
              & (y[i] < f[i]).any(axis=1) & (y[i] > f[i]).any(axis=1))
        if not ok.any():
            continue
        j = np.where(ok, space, -1.).argmax()
        x[i], f[i], dirs[i] = z[i, j], y[i, j], proposals[j]
        log.append(dict(slot=int(i)+1, batch_end=fe, scale=scale, direction_before=float(gap),
                        direction_after=float(space[j]), f=f[i].tolist()))


def refine(model, x, f, seed, extra=EXTRA):
    """Identical live search for every method. Return the last population as is."""
    x, f = np.array(x, float), np.array(f, float)
    k, d = x.shape
    lower, upper = model.lbound, model.ubound
    span = upper - lower
    rng = np.random.default_rng(seed)
    calls = Counter()
    fe = accepted = 0
    slots = np.arange(k)
    moves_log = []
    three = f.shape[1] == 3

    def evaluate(z):
        nonlocal fe
        n = len(z)
        if fe+n > extra:
            raise RuntimeError("Exceeded the shared search budget")
        y = model(z)
        calls[n] += 1
        fe += n
        assert np.isfinite(y).all()
        return y

    def poll(z, active=slots, coordinate=False):
        nonlocal accepted
        z = np.clip(z, lower, upper)
        q = z.shape[1]
        n = len(active) * q
        y = evaluate(z.reshape(n, d)).reshape(len(active), q, -1)
        delta = y - f[active, None]
        eligible = (delta <= 0).all(axis=-1) & (delta < 0).any(axis=-1)
        best = np.where(eligible, delta.sum(axis=-1), np.inf).argmin(axis=1)
        idx = np.flatnonzero(eligible.any(axis=1))
        x[active[idx]], f[active[idx]] = z[idx, best[idx]], y[idx, best[idx]]
        accepted += len(idx)
        if three and coordinate:
            # The same chord can represent a smaller gap on a smaller front.
            # Estimate a conservative scale from the live population only.
            scale = min(1., float(np.linalg.norm(f, axis=1).min()))
            if 0 < scale and scale * closest(unit(f))[0] < GAP:
                diversify(x, f, z, y, fe, moves_log, scale)

    trial = None
    if three and extra >= d*(PER_AXIS+9*k):
        trial = locate(evaluate, x[np.linalg.norm(f, axis=1).argmin()], lower, upper, rng)
    probe_fe = fe
    for j in rng.permutation(d):
        z = np.repeat(x[:, None], 9, axis=1)
        if three:
            z[:, :, j] = rng.uniform(lower[j], upper[j], (k,9))
            if trial is not None:
                z[:, 0, j] = trial[j]
        else:
            z[:, :, j] = np.linspace(lower[j], upper[j], 9)
        poll(z, coordinate=True)
    # Explore coupled changes where improving either coordinate alone is impossible.
    # Sample pairs without replacement, reserving at least half for random polls.
    pairs = rng.permutation(list(combinations(range(d), 2)))
    ratios = np.array([[1., -1.], [1., -.5], [.5, -1.]])
    moves = np.vstack((ratios, -ratios))
    cap = (extra - fe) // (2 * k * len(moves) * 8)
    for level in range(8):
        if not cap:
            break
        i, j = pairs[:cap].T
        delta = np.zeros((len(i), len(moves), d))
        delta[np.arange(len(i)), :, i] = moves[:, 0]
        delta[np.arange(len(j)), :, j] = moves[:, 1]
        scale = rng.uniform(.075, .125) if three else .1
        poll(x[:, None] + span * (scale / 2**level) * delta.reshape(-1, d))
    start = fe
    while fe < extra:
        # For K=24, the same seed-selected 16 positions receive the final FE.
        active = slots if extra - fe >= k else rng.permutation(k)[:extra-fe]
        batch = min(32, (extra - fe)//len(active))
        scale = 0.12 * 10 ** (-4 * (fe-start)/(extra-start))
        noise = rng.normal(size=(len(active), batch, d))
        # Also poll coordinate pairs to allow compensating changes.
        indices = rng.random((len(active), batch//2, d)).argsort(axis=2)[:, :, :2]
        mask = np.zeros((len(active), batch//2, d), bool)
        np.put_along_axis(mask, indices, True, axis=2)
        noise[:, :batch//2] *= mask
        poll(x[active, None] + span * scale * noise, active)
    assert fe == extra == sum(n*c for n,c in calls.items())
    return dict(x=x.tolist(), f=f.tolist(), refinement_evals=fe,
                refinement_batches=dict(calls), accepted_moves=accepted, direction_moves=moves_log,
                **({"probe_fe": probe_fe} if three else {}))
