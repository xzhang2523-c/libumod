"""LibMOON components used by LibUMOD, distributed under the adjacent MIT license.

Source https://github.com/xzhang2523-c/libmoon/tree/17e0e1471a03dab15eb4254472119361f49a4245
The subset keeps the NumPy objectives, SBX, polynomial mutation, modified
Tchebycheff decomposition, MOEA/D and the preference network.
"""
from __future__ import annotations

from typing import Any
import argparse
import copy
import numpy as np
from numpy import array
from scipy.spatial.distance import cdist
import torch
from torch import nn, Tensor


# libmoon/problem/synthetic/mop.py
class BaseMOP:

    def __init__(self, n_var: int, n_obj: int, lbound: np.ndarray=None, ubound: np.ndarray=None, n_cons: int=0) -> None:
        self.n_var = n_var
        self.n_obj = n_obj
        self.n_cons = n_cons
        if type(lbound) != type(None):
            self.lbound = lbound
        if type(ubound) != type(None):
            self.ubound = ubound

    @property
    def get_number_variable(self) -> int:
        return self.n_var

    @property
    def get_number_objective(self) -> int:
        return self.n_obj

    @property
    def get_lower_bound(self) -> np.ndarray:
        return self.lbound

    @property
    def get_upper_bound(self) -> np.ndarray:
        return self.ubound

    @property
    def has_constraint(self) -> bool:
        return self.n_cons > 0

    def __call__(self, x):
        return self._evaluate_numpy(np.atleast_2d(x))


# libmoon/problem/synthetic/zdt.py
class ZDT1(BaseMOP):

    def __init__(self, n_var=30, n_obj=2):
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        super().__init__(n_var=n_var, n_obj=n_obj, lbound=lbound, ubound=ubound)
        self.problem_name = 'ZDT1'
        self.gradient_lbound = lbound.copy()
        self.gradient_lbound[0] = 1e-05

    def _evaluate_numpy(self, x: np.ndarray):
        assert len(x.shape) == 2
        n = x.shape[-1]
        f1 = x[:, 0]
        g = 1 + 9 / (n - 1) * np.sum(x[:, 1:], axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        return np.stack((f1, f2), axis=1)


# libmoon/problem/synthetic/zdt.py
class ZDT2(BaseMOP):

    def __init__(self, n_var=30, n_obj=2):
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        super().__init__(n_var=n_var, n_obj=n_obj, lbound=lbound, ubound=ubound)
        self.problem_name = 'ZDT2'

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = x[:, 0]
        g = 1 + 9 * np.mean(x[:, 1:], axis=1)
        f2 = g * (1 - (f1 / g) ** 2)
        return np.stack((f1, f2), axis=1)


# libmoon/problem/synthetic/zdt.py
class ZDT4(BaseMOP):

    def __init__(self, n_var=10, n_obj=2, lbound=None, ubound=None):
        lbound = -5 * np.ones(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = 5 * np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        lbound[0] = 0
        ubound[0] = 1
        super().__init__(n_var=n_var, n_obj=n_obj, lbound=lbound, ubound=ubound)
        self.problem_name = 'ZDT4'

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = x[:, 0]
        g = 1 + 10 * (self.n_var - 1) + np.sum(x[:, 1:] ** 2 - 10 * np.cos(4 * np.pi * x[:, 1:]), axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        return np.stack((f1, f2), axis=1)


# libmoon/problem/synthetic/dtlz.py
class _DTLZ(BaseMOP):
    kind = 0

    def __init__(self, n_var=30, n_obj=3, lbound=None, ubound=None):
        if not isinstance(n_obj, int) or not isinstance(n_var, int) or (not 2 <= n_obj <= n_var):
            raise ValueError('DTLZ requires integer n_var >= n_obj >= 2')
        lower = np.zeros(n_var) if lbound is None else np.asarray(lbound).copy()
        upper = np.ones(n_var) if ubound is None else np.asarray(ubound).copy()
        if lower.shape != (n_var,) or upper.shape != (n_var,) or np.any(lower >= upper):
            raise ValueError('Bounds must have n_var entries and lower < upper')
        super().__init__(n_var, n_obj, lower, upper)
        self.problem_name = f'DTLZ{self.kind}'

    def _evaluate(self, x, xp):
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError('Expected a matrix with n_var columns')
        tail = x[:, self.n_obj - 1:] - 0.5
        g = (tail ** 2).sum(axis=1)
        if self.kind in (1, 3):
            g = 100 * (tail ** 2 + 2 * xp.sin(10 * np.pi * tail) ** 2).sum(axis=1)
        angles = x[:, :self.n_obj - 1] ** getattr(self, 'alpha', 1) * (np.pi / 2)
        values = []
        for i in range(self.n_obj):
            value = (1 + g) * (0.5 if self.kind == 1 else 1)
            for j in range(self.n_obj - i - 1):
                if self.kind == 1:
                    factor = x[:, j]
                elif self.kind == 3:
                    factor = xp.sin((1 - x[:, j]) * (np.pi / 2))
                else:
                    factor = xp.cos(angles[:, j])
                value = value * factor
            if i:
                j = self.n_obj - i - 1
                value = value * (1 - x[:, j] if self.kind == 1 else xp.sin(angles[:, j]))
            values.append(value)
        return xp.stack(values, axis=1)

    def _evaluate_numpy(self, x):
        return self._evaluate(x, np)


# libmoon/problem/synthetic/dtlz.py
class DTLZ1(_DTLZ):
    kind = 1


# libmoon/problem/synthetic/dtlz.py
class DTLZ2(_DTLZ):
    kind = 2


# libmoon/problem/synthetic/dtlz.py
class DTLZ3(_DTLZ):
    kind = 3


# libmoon/model/simple.py
class PFLModel(nn.Module):

    def __init__(self, n_obj):
        super(PFLModel, self).__init__()
        self.fc1 = nn.Linear(n_obj - 1, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, n_obj)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# libmoon/util/prefs.py
def pref2angle(pref):
    if type(pref) == torch.Tensor:
        angle = torch.arctan2(pref[:, 1], pref[:, 0])
        angle = angle.unsqueeze(1)
    else:
        angle = np.arctan2(pref[:, 1], pref[:, 0])
    return angle


# libmoon/util/prefs.py
def angle2pref(angle):
    if type(angle) == torch.Tensor:
        angle = angle.reshape(-1)
        return torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    else:
        angle = np.asarray(angle).reshape(-1)
        return np.stack([np.cos(angle), np.sin(angle)], axis=1)


# libmoon/solver/moea/utils/decomposition.py
def Tchebycheff(f: np.ndarray, lamda: np.ndarray, ref_point: np.ndarray) -> np.ndarray:
    assert f.ndim * lamda.ndim * ref_point.ndim == 1
    return np.max(lamda * (f - ref_point))


# libmoon/solver/moea/utils/decomposition.py
def modified_Tchebycheff(f: np.ndarray, lamda: np.ndarray, ref_point: np.ndarray) -> np.ndarray:
    return Tchebycheff(f, 1 / lamda, ref_point)


# libmoon/solver/moea/utils/utils_ea.py
def population_initialization(n_pop, problem, method: str='random'):
    lb = problem.get_lower_bound
    ub = problem.get_upper_bound
    dim = problem.get_number_variable
    if method == 'random':
        return lb + (ub - lb) * np.random.rand(n_pop, dim)


# libmoon/solver/moea/utils/utils_ea.py
def repair_clamp(Xp, xl, xu):
    I = np.where(Xp < xl)
    Xp[I] = xl[I]
    I = np.where(Xp > xu)
    Xp[I] = xu[I]
    return Xp


# libmoon/solver/moea/utils/utils_ea.py
def neighborhood_selection(n_pop, neighbors, n_selects=2, prob=0.9):
    assert neighbors.ndim == 1
    if np.random.random() < prob:
        P = np.random.choice(neighbors, n_selects, replace=False)
    else:
        P = np.random.permutation(n_pop)[:n_selects]
    return P


# libmoon/solver/moea/utils/population.py
class population:

    def __call__(self, pop, F=None, G=None, ind=None) -> Any:
        if ind is None:
            self.pop = pop
            self.n_pop, self.n_var = self.pop.shape
            self.F = F
            self.G = G
        else:
            self.pop[ind] = pop
            if F is not None:
                self.F[ind] = F
            if G is not None:
                self.G[ind] = G

    def __getitem__(self, index):
        return self.pop[index]

    @property
    def X(self) -> np.ndarray:
        return self.pop

    def evaluate(self, problem):
        self.F = problem(self.pop)

    def update(self, pop):
        self.pop = pop

    def parent_select(self, P):
        return np.atleast_2d(self.pop[P])


# libmoon/solver/moea/utils/genetic_operator.py
def cross_sbx(X, xl, xu, eta=15, prob_var=0.5, prob_bin=0.5, eps=1e-14, n_offsprings=1):
    n_parents, n_var = X.shape
    cross = np.random.random(n_var) < prob_var
    too_close = np.abs(X[0] - X[1]) <= eps
    cross[too_close] = False
    cross[xl == xu] = False
    y1 = np.min(X, axis=0)[cross]
    y2 = np.max(X, axis=0)[cross]
    _xl = xl[cross]
    _xu = xu[cross]
    eta = np.full((n_var,), eta)[cross]
    prob_bin = np.full((n_var,), prob_bin)[cross]
    rand = np.random.random(len(eta))

    def calc_betaq(beta):
        alpha = 2.0 - np.power(beta, -(eta + 1.0))
        mask, mask_not = (rand <= 1.0 / alpha, rand > 1.0 / alpha)
        betaq = np.zeros(mask.shape)
        betaq[mask] = np.power(rand * alpha, 1.0 / (eta + 1.0))[mask]
        betaq[mask_not] = np.power(1.0 / (2.0 - rand * alpha), 1.0 / (eta + 1.0))[mask_not]
        return betaq
    delta = y2 - y1
    beta = 1.0 + 2.0 * (y1 - _xl) / delta
    betaq = calc_betaq(beta)
    c1 = 0.5 * (y1 + y2 - betaq * delta)
    beta = 1.0 + 2.0 * (_xu - y2) / delta
    betaq = calc_betaq(beta)
    c2 = 0.5 * (y1 + y2 + betaq * delta)
    b = np.random.random(len(prob_bin)) < prob_bin
    tmp = np.copy(c1[b])
    c1[b] = c2[b]
    c2[b] = tmp
    Q = np.copy(X)
    Q[0, cross] = c1
    Q[1, cross] = c2
    Q[0] = repair_clamp(Q[0], xl, xu)
    Q[1] = repair_clamp(Q[1], xl, xu)
    if n_offsprings == 1:
        rand = np.random.random() < 0.5
        Q[0, rand] = Q[1, rand]
        Q = Q[[0]]
    return Q


# libmoon/solver/moea/utils/genetic_operator.py
def mut_pm(X, xl, xu, eta=15, prob=None, at_least_once=False):
    n, n_var = X.shape
    if prob is None:
        prob = min(0.5, 1 / n_var)
    eta = np.full((n,), eta)
    prob = np.full((n,), prob)
    Xp = np.full(X.shape, np.inf)
    mut = mut_binomial(n, n_var, prob, at_least_once=at_least_once)
    mut[:, xl == xu] = False
    Xp[:, :] = X
    _xl = np.repeat(xl[None, :], X.shape[0], axis=0)[mut]
    _xu = np.repeat(xu[None, :], X.shape[0], axis=0)[mut]
    X = X[mut]
    eta = np.tile(eta[:, None], (1, n_var))[mut]
    delta1 = (X - _xl) / (_xu - _xl)
    delta2 = (_xu - X) / (_xu - _xl)
    mut_pow = 1.0 / (eta + 1.0)
    rand = np.random.random(X.shape)
    mask = rand <= 0.5
    mask_not = np.logical_not(mask)
    deltaq = np.zeros(X.shape)
    xy = 1.0 - delta1
    val = 2.0 * rand + (1.0 - 2.0 * rand) * np.power(xy, eta + 1.0)
    d = np.power(val, mut_pow) - 1.0
    deltaq[mask] = d[mask]
    xy = 1.0 - delta2
    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * np.power(xy, eta + 1.0)
    d = 1.0 - np.power(val, mut_pow)
    deltaq[mask_not] = d[mask_not]
    _Y = X + deltaq * (_xu - _xl)
    _Y[_Y < _xl] = _xl[_Y < _xl]
    _Y[_Y > _xu] = _xu[_Y > _xu]
    Xp[mut] = _Y
    return Xp


# libmoon/solver/moea/utils/genetic_operator.py
def mut_binomial(n, m, prob, at_least_once=True):
    prob = np.ones(n) * prob
    M = np.random.random((n, m)) < prob[:, None]
    if at_least_once:
        M = row_at_least_once_true(M)
    return M


# libmoon/solver/moea/utils/genetic_operator.py
def row_at_least_once_true(M):
    _, d = M.shape
    for k in np.where(~np.any(M, axis=1))[0]:
        M[k, np.random.randint(d)] = True
    return M


# libmoon/solver/moea/utils/termination.py
class termination:

    def __init__(self) -> None:
        pass

    def __call__(self, nfe: int=0, gen: int=0) -> bool:
        self.nfe += nfe
        self.gen += gen

    def setup(self, nfe: int=0, gen: int=0, max_nfe: int=np.inf, max_gen: int=np.inf) -> None:
        self.nfe = nfe
        self.gen = gen
        self.max_nfe = max_nfe
        self.max_gen = max_gen

    @property
    def has_next(self) -> bool:
        return self.nfe < self.max_nfe and self.gen < self.max_gen


# libmoon/solver/moea/moead.py
class MOEAD:

    def __init__(self, mop: any=None, ref_vec: np.ndarray=None, n_neighbors: int=10):
        self.name = 'MOEAD'
        self.mop = copy.deepcopy(mop)
        self.ref_vec = ref_vec
        self.n_neighbors = n_neighbors
        self.pop = population()

        self.termina = termination()

    def setup(self, mop: any=None, args: argparse.Namespace=None, max_gen: int=100, pop_size: int=100) -> None:
        self.args = args
        if mop is not None:
            self.mop = mop
        if self.mop is None:
            raise ValueError('Provide a problem in the constructor or setup')
        if self.mop.has_constraint:
            raise ValueError('MOEA/D supports unconstrained problems only')
        self.termina.setup(max_gen=max_gen)
        self.n_pop = len(self.ref_vec)
        pop = population_initialization(self.n_pop, self.mop)
        f = self.mop(pop)
        self.z_star = np.min(f, axis=0)
        self.pop(pop, f)
        self.termina(nfe=self.n_pop)
        self.neighbors = np.argsort(cdist(self.ref_vec, self.ref_vec), axis=1)[:, :self.n_neighbors]
        self.decomposition = modified_Tchebycheff
        self.gen = 0

    def step(self):
        self.gen += 1
        for k in np.random.permutation(self.n_pop):
            P = neighborhood_selection(self.n_pop, self.neighbors[k])
            X = self.pop.parent_select(P)
            off_cross = cross_sbx(X, self.mop.get_lower_bound, self.mop.get_upper_bound)
            off = mut_pm(off_cross, self.mop.get_lower_bound, self.mop.get_upper_bound)
            off_f = self.mop(off).squeeze()
            self.z_star = np.minimum(self.z_star, off_f)
            self._update_neighbor(off, off_f, self.neighbors[k])

        self.termina(nfe=self.n_pop, gen=1)

    def _update_neighbor(self, off, off_f, neighbors):
        for i in neighbors:
            if self.decomposition(off_f, self.ref_vec[i], self.z_star) <= self.decomposition(self.pop.F[i], self.ref_vec[i], self.z_star):
                self.pop(off, F=off_f, ind=i)


# libmoon/problem/synthetic/re_problem.py
class RE21(BaseMOP):

    def __init__(self, n_var=4, n_obj=2, lbound=np.zeros(4), ubound=np.ones(4)):
        self.problem_name = 'RE21'
        self.n_var = n_var
        self.n_obj = n_obj
        self.n_cons = 0
        self.n_original_constraints = 0
        self.ideal = array([1237.8414230005742, 0.002761423749158419])
        self.nadir = np.array([2886.3695604236013, 0.039999999999998245])
        F = 10.0
        sigma = 10.0
        tmp_val = F / sigma
        self.ubound = np.full(self.n_var, 3 * tmp_val)
        self.lbound = np.zeros(self.n_var)
        self.lbound[0] = tmp_val
        self.lbound[1] = np.sqrt(2.0) * tmp_val
        self.lbound[2] = np.sqrt(2.0) * tmp_val
        self.lbound[3] = tmp_val

    def _evaluate_numpy(self, x):
        n_sub = len(x)
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        f = np.zeros((n_sub, self.n_obj))
        F = 10.0
        sigma = 10.0
        E = 2.0 * 100000.0
        L = 200.0
        f[:, 0] = L * (2 * x1 + np.sqrt(2.0) * x2 + np.sqrt(x3) + x4)
        f[:, 1] = F * L / E * (2.0 / x1 + 2.0 * np.sqrt(2.0) / x2 - 2.0 * np.sqrt(2.0) / x3 + 2.0 / x4)
        f_arr_norm = (f - self.ideal) / (self.nadir - self.ideal)
        f_arr_norm[:, 0] = 0.5 * f_arr_norm[:, 0]
        return f_arr_norm


# libmoon/problem/synthetic/re_problem.py
class RE22(BaseMOP):

    def __init__(self, n_var=3, n_obj=2, lbound=np.zeros(30), ubound=np.ones(30)):
        self.n_var = n_var
        self.n_obj = n_obj
        self.problem_name = 'RE22'
        self.n_cons = 0
        self.n_original_constraints = 2
        self.ideal = np.array([5.88, 0.0])
        self.nadir = np.array([361.262944647, 180.01547])
        self.ubound = np.zeros(self.n_var)
        self.lbound = np.zeros(self.n_var)
        self.lbound[0] = 0.2
        self.lbound[1] = 0.0
        self.lbound[2] = 0.0
        self.ubound[0] = 15
        self.ubound[1] = 20
        self.ubound[2] = 40
        self.n_var = n_var
        self.n_obj = n_obj
        self.feasible_vals = np.array([0.2, 0.31, 0.4, 0.44, 0.6, 0.62, 0.79, 0.8, 0.88, 0.93, 1.0, 1.2, 1.24, 1.32, 1.4, 1.55, 1.58, 1.6, 1.76, 1.8, 1.86, 2.0, 2.17, 2.2, 2.37, 2.4, 2.48, 2.6, 2.64, 2.79, 2.8, 3.0, 3.08, 3, 10, 3.16, 3.41, 3.52, 3.6, 3.72, 3.95, 3.96, 4.0, 4.03, 4.2, 4.34, 4.4, 4.65, 4.74, 4.8, 4.84, 5.0, 5.28, 5.4, 5.53, 5.72, 6.0, 6.16, 6.32, 6.6, 7.11, 7.2, 7.8, 7.9, 8.0, 8.4, 8.69, 9.0, 9.48, 10.27, 11.0, 11.06, 11.85, 12.0, 13.0, 14.0, 15.0])

    def _evaluate_numpy(self, x):
        n_sub = len(x)
        f = np.zeros((n_sub, self.n_obj))
        g = np.zeros((n_sub, self.n_original_constraints))
        idx_arr = [np.abs(np.asarray(self.feasible_vals) - x0).argmin() for x0 in x[:, 0]]
        x1 = array([self.feasible_vals[idx] for idx in idx_arr])
        x2 = x[:, 1]
        x3 = x[:, 2]
        f[:, 0] = 29.4 * x1 + 0.6 * x2 * x3
        g[:, 0] = x1 * x3 - 7.735 * (x1 * x1 / x2) - 180.0
        g[:, 1] = 4.0 - x3 / x2
        g = np.where(g < 0, -g, 0)
        f[:, 1] = g[:, 0] + g[:, 1]
        f_norm = (f - self.ideal) / (self.nadir - self.ideal)
        f_norm[:, 0] = 0.5 * f_norm[:, 0]
        return f_norm
