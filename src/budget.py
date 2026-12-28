"""Record one evaluation for each candidate sent to the real objective function."""

import hashlib
from collections import Counter

import numpy as np

DIMS = {"ZDT1": 30, "ZDT2": 30, "ZDT4": 10, "DTLZ1": 7, "DTLZ2": 12, "DTLZ3": 12, "RE21": 4, "RE22": 3}
METHODS = ["MOEA/D", "NSGA-III", "SMS-EMOA", "UMOD"]
POPULATIONS = {2: 16, 3: 24}
GAP = 1e-3
B = 40000
SEEDS = 31


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def engineering_bounds(problem):
    """Decision bounds shared by initialization and the engineering problems."""
    if problem == "RE21":
        return np.array([1.0, np.sqrt(2.0), np.sqrt(2.0), 1.0]), np.full(4, 3.0)
    if problem == "RE22":
        return np.array([0.2, 0.0, 0.0]), np.array([15.0, 20.0, 40.0])
    raise KeyError(problem)


def initial(problem, seed):
    x = np.random.RandomState(seed).rand(population(problem), DIMS[problem])
    if problem == "ZDT4":
        x[:, 1:] = x[:, 1:] * 10 - 5
    if problem in ("RE21", "RE22"):
        low, high = engineering_bounds(problem)
        x = low + (high - low) * x
    return x


def objectives(problem):
    return 3 if problem.startswith("DTLZ") else 2


def population(problem):
    return POPULATIONS[objectives(problem)]


def groups(problem=None):
    """Run each problem at its fixed population size."""
    if problem is not None:
        if problem not in DIMS:
            raise ValueError(problem)
        return {population(problem): [problem]}
    return {k: [p for p in DIMS if population(p) == k] for k in POPULATIONS.values()}


def checkpoints():
    """Two-objective model fits occur at complete 4,000-FE generations."""
    return list(range(4000, B + 1, 4000))


def finish_generation(a, selection, crossover, mutation):
    """LibMOON SBX loop truncated to the remaining paid offspring."""
    size = population(a.mop.problem_name)
    remaining = B - a.mop.n
    if not remaining:
        return
    assert 0 < remaining < size and a.args.crossover == "sbx"
    lo, hi = a.mop.get_lower_bound, a.mop.get_upper_bound
    for k in np.random.permutation(size)[:remaining]:
        parents = a.pop.parent_select(selection(size, a.neighbors[k]))
        off = mutation(crossover(parents, lo, hi), lo, hi)
        f = a.mop(off).squeeze()
        a.z_star = np.minimum(a.z_star, f)
        a._update_neighbor(off, f, a.neighbors[k])
    a.termina(nfe=remaining, gen=1)


class Budget:
    def __init__(self, model, seed):
        self.model = model
        self.seed = seed
        self.problem_name = model.problem_name
        self.n_var = model.n_var
        self.n_obj = model.n_obj
        self.has_constraint = model.has_constraint
        self.get_number_variable = model.get_number_variable
        self.get_number_objective = model.get_number_objective
        self.get_lower_bound = self.lbound = model.lbound
        self.get_upper_bound = self.ubound = model.ubound
        self.n = 0
        self.calls = Counter()
        self.init_hash = None

    def __call__(self, x):
        count = 1 if x.ndim == 1 else len(x)
        if self.n == 0:
            np.testing.assert_array_equal(x, initial(self.problem_name, self.seed))
            self.init_hash = signature(x)
        if self.n + count > B:
            raise RuntimeError((self.problem_name, self.n, count))
        y = self.model(x)
        assert y.shape == (count, self.n_obj)
        self.n += count
        self.calls[count] += 1
        return y

    def result(self, method, x, f, n_reported):
        assert self.n == n_reported == B
        assert self.n == sum(c * n for c, n in self.calls.items())
        assert self.init_hash == signature(initial(self.problem_name, self.seed))
        size = population(self.problem_name)
        assert x.shape == (size, self.n_var) and np.all((x >= self.lbound) & (x <= self.ubound))
        assert f.shape == (size, self.n_obj) and np.isfinite(f).all()
        return dict(
            problem=self.problem_name,
            method=method,
            seed=self.seed,
            dimension=self.n_var,
            objectives=self.n_obj,
            evaluations=self.n,
            solver_nfe=int(n_reported),
            init_sha256=self.init_hash,
            batches=dict(self.calls),
            x=x.tolist(),
            f=f.tolist(),
        )


def directions(m):
    if m == 3:
        from simplex import weights
        return weights()
    a = np.linspace(0.001, np.pi / 2 - 0.001, POPULATIONS[m])
    return np.c_[np.cos(a), np.sin(a)]
