"""Three-objective UMOD with a learned radial map and live decomposition search.

The solver gets objective evaluations and box bounds only. It has no access to
a Pareto front, a convergence test, the scoring code or a candidate archive.
"""
import numpy as np

from basin_search import locate, PER_AXIS
from budget import B, DIMS, GAP, POPULATIONS, Budget, initial
from simplex import weights

K = POPULATIONS[3]
I, J = np.triu_indices(K, 1)
RECIPE = dict(warmup=8000, period=4000, steps=256, rate=.002)


def norm(x):
    return np.sqrt((x*x).sum(axis=-1))


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-15)


def spacing(x):
    return float(norm(x[I]-x[J]).min())


def schedule(period, warmup):
    """FE targets including the last, possibly incomplete generation."""
    if period <= 0 or not K <= warmup <= B:
        raise ValueError("Invalid period or warmup")
    return [n//K*K for n in range(warmup, B, period)] + [B]


def fit(f):
    """Fit inverse squared radius u'Au from attained rays, not assigned labels."""
    u = unit(f)
    z = (u[:, :, None]*u[:, None, :]).reshape(K, 9)
    y = 1/np.maximum(norm(f), 1e-12)**2
    scale = np.median(y)
    # Small ridge towards an isotropic prior for ill-conditioned populations.
    a = np.linalg.solve(z.T@z + 1e-8*np.eye(9), z.T@y + 1e-8*scale*np.eye(3).ravel())
    a = a.reshape(3, 3)
    eig, v = np.linalg.eigh((a+a.T)/2)
    return (v*np.maximum(eig, 1e-9*scale))@v.T


def predict(w, a):
    return w / np.sqrt(((w@a)*w).sum(axis=1, keepdims=True))


def ascent(w, a, temperature):
    """Differentiate the smooth minimum of the predicted Euclidean distances."""
    f = predict(w, a)
    diff = f[I]-f[J]
    gap = norm(diff)
    weight = np.exp((gap.min()-gap)/temperature)
    g = diff*(weight/(weight.sum()*np.maximum(gap, 1e-15)))[:, None]
    df = np.zeros_like(f)
    np.add.at(df, I, g)
    np.add.at(df, J, -g)
    # Chain rule for w -> w / sqrt(w' A w).
    return norm(f)[:, None]*(df - (df*f).sum(axis=1, keepdims=True)*(f@a))


def adjust(w, f, steps, floor, rate0):
    """Update all rays jointly. Only the model chooses the next preference set."""
    a = fit(f)
    start = best = spacing(predict(w, a))
    chosen = w
    m = v = 0.
    for t in range(1, steps+1):
        frac = (t-1)/steps
        g = ascent(w, a, start*.05*10**(-3*frac))
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        rate = rate0*(1-frac)**1.5*np.sqrt(1-.999**t)/(1-.9**t)
        w = unit(np.maximum(w + rate*m/(np.sqrt(v)+1e-12), 0.))
        score = spacing(predict(w, a))
        gap = spacing(w)
        if score > best and gap >= floor:
            best, chosen = score, w
    return chosen


def merit(y, w):
    """Radius plus a scale-relative penalty for missing the target direction."""
    return norm(y)*(1 + 4*norm(unit(y)-w))


def accept(x, f, w, z, y, log):
    """Compete within a slot, then check its winner against all surviving slots."""
    k = len(z)
    log["attempts"] += k*z.shape[1]
    cost = merit(y, w[:k, None])
    best = cost.argmin(axis=1)
    eligible = np.flatnonzero(cost[np.arange(k), best] < merit(f[:k], w[:k]))
    u = unit(f)
    for i in eligible:
        j = best[i]
        child = y[i, j]
        ray = unit(child)
        d, c = norm(f-child), norm(u-ray)
        d[i] = c[i] = np.inf
        gap, chord = float(d.min()), float(c.min())
        if min(gap, chord) < GAP:
            log["rejected"] += 1
            log["exact_rejected"] += int(gap == 0.)
            log["direction_rejections"] += int(chord < GAP)
            continue
        log["min_direction_gap"] = min(chord, log["min_direction_gap"])
        log["min_accepted_gap"] = min(gap, log["min_accepted_gap"])
        log["writes"] += 1
        x[i], f[i], u[i] = z[i, j], child, ray
        log["duplicate_writes"] += int((f == child).all(axis=1).sum() > 1)


def evolve(model, x, f, w, target, rng, log, state):
    """Interleave differential evolution and bounded coordinate polls in each epoch."""
    d = x.shape[1]
    neighbors = np.argsort(norm(w[:, None]-w), axis=1)[:, 1:6]
    low, high = model.lbound, model.ubound
    idx = np.arange(K)
    while model.n < target:
        left = target-model.n
        k = min(K, left)
        q = min(6, left//k)
        if state["gen"] % d == 0:
            state["axes"] = rng.permutation(d)
        axis = state["axes"][state["gen"] % d]
        z = np.repeat(x[:, None, :], q, axis=1)
        count = min(q, 2)
        for j in range(count):
            # Differential mutations among nearby parents, with binomial crossover.
            ids = rng.random(neighbors.shape).argsort(axis=1)[:, :3]
            r, s, t = neighbors[idx[:, None], ids].T
            base = x[r] if j == 0 else x
            mutant = base + rng.uniform(.4, .9, (K, 1))*(x[s]-x[t])
            mask = rng.random(x.shape) < .5
            mask[idx, rng.integers(d, size=K)] = True
            z[:, j] = np.where(mask, mutant, x)
        scale = state["step"][axis]
        offsets = np.array([-1., 1., -.5, .5])[:q-count]
        z[:, count:, axis] += (high[axis]-low[axis])*scale*offsets
        state["step"][axis] = max(1e-11, rng.uniform(.41, .52)*scale)
        z = np.clip(z[:k], low, high)
        y = model(z.reshape(-1, d)).reshape(k, q, 3)
        accept(x, f, w, z, y, log)
        state["gen"] += 1
        state["de"] += k*count
        state["poll"] += k*(q-count)


def solve(p, seed):
    import headless

    rng = np.random.default_rng(seed)
    objective = getattr(headless, p)(n_var=DIMS[p], n_obj=3)
    model = Budget(objective, seed)
    initial_weights = weights()
    w = unit(initial_weights)
    floor = .5*spacing(w)
    x = initial(p, seed)
    f = model(x)
    d = x.shape[1]
    state = dict(gen=0, step=rng.uniform(.16, .31, d), de=0, poll=0)
    log = dict(attempts=0, writes=0,
               rejected=0, duplicate_writes=0, exact_rejected=0, direction_rejections=0,
               min_accepted_gap=np.inf, min_direction_gap=np.inf)
    # Include coordinate probes in the solver budget before the first model fit.
    trial = locate(model, x[norm(f).argmin()], model.lbound, model.ubound, rng)
    probes = model.n - K
    assert probes == d*PER_AXIS
    for axis in rng.permutation(d):
        z = x.copy()
        z[:, axis] = trial[axis]
        accept(x, f, w, z[:, None], model(z)[:, None], log)
        state["poll"] += K
    if RECIPE["warmup"]//K*K <= model.n:
        raise ValueError("The first fit must allow time for exploration and evolution")
    for target in schedule(RECIPE["period"], RECIPE["warmup"]):
        evolve(model, x, f, w, target, rng, log, state)
        if model.n < B:
            new = adjust(w, f, RECIPE["steps"], floor, RECIPE["rate"])
            # Reset the poll radius using the measured tracking error.
            shift = norm(new-unit(f)).max()
            state["step"] = np.maximum(state["step"], min(.25, .75*shift))
            w = new
    assert state["de"] + state["poll"] == log["attempts"] == B-K-probes
    return model.result("UMOD", x, f, model.n)
