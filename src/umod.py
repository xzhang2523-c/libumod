"""UMOD for the two-objective benchmarks. The three-objective solver is in umod3d.py."""
import copy
from types import SimpleNamespace

import numpy as np
import torch

from budget import B, DIMS, GAP, POPULATIONS, Budget, checkpoints, directions
from headless import MOEAD, PFLModel, ZDT1, ZDT2, ZDT4, angle2pref, pref2angle
from re_unit import RE21, RE22

K = POPULATIONS[2]
PROBLEMS = {cls.__name__: cls for cls in (ZDT1, ZDT2, ZDT4, RE21, RE22)}


class SingleReplacement(MOEAD):
    """Only the first eligible neighbor can change, subject to a population-wide gap."""

    def _update_neighbor(self, off, off_f, neighbors):
        for i in neighbors:
            w = self.ref_vec[i]
            if self.decomposition(off_f, w, self.z_star) <= self.decomposition(
                self.pop.F[i], w, self.z_star
            ):
                distances = np.linalg.norm(self.pop.F - off_f, axis=1)
                distances[i] = np.inf
                if distances.min() >= GAP:
                    self.pop(off, F=off_f, ind=i)
                return


def init(p, seed):
    np.random.seed(seed)
    model = Budget(PROBLEMS[p](n_var=DIMS[p], n_obj=2), seed)
    a = SingleReplacement(mop=model, ref_vec=directions(2), n_neighbors=3)
    a.setup(args=SimpleNamespace(crossover="sbx"), max_gen=B // K - 1, pop_size=K)
    return a, np.random.get_state()


def step(job):
    (a, state), w, steps = job
    np.random.set_state(state)
    a.ref_vec = w
    distances = np.linalg.norm(w[:, None, :] - w[None, :, :], axis=2)
    a.neighbors = np.argsort(distances, axis=1)[:, :a.n_neighbors]
    for _ in range(steps):
        a.step()
    return a, np.random.get_state()


def min_distance(y):
    # Exclude each solution from its own nearest-neighbor search.
    d = torch.cdist(y, y, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    return d.masked_fill(torch.eye(K, device=y.device, dtype=torch.bool), torch.inf).amin((1, 2))


def make_net(keys, dev):
    models = []
    for _, s in keys:
        torch.manual_seed(s)
        models.append(PFLModel(2))
    params, buffers = torch.func.stack_module_state(models)
    params = {k: v.detach().to(dev).requires_grad_() for k, v in params.items()}
    base = copy.deepcopy(models[0]).to("meta")

    def forward(p, x):
        return torch.func.functional_call(base, (p, buffers), (x,))

    def predict(x):
        return torch.vmap(forward)(params, x)

    return predict, torch.optim.Adam(params.values(), lr=0.001, foreach=False)


def adjust(predict, optimizer, ws, fs, device):
    """Fit the front and keep the best full angle set visited by projected Adam."""
    angles = np.array([pref2angle(w) for w in ws])[..., None]
    a = torch.tensor(angles, dtype=torch.float32, device=device)
    f = torch.tensor(fs, dtype=torch.float32, device=device)
    for _ in range(500):
        optimizer.zero_grad(set_to_none=True)
        (predict(a) - f).square().sum().backward()
        optimizer.step()

    a.requires_grad_()
    adam = torch.optim.Adam([a], lr=0.01, foreach=False)
    best = a.detach().clone()
    best_score = min_distance(predict(a)).detach()
    for t in range(1000):
        adam.param_groups[0]["lr"] = 0.01 * (1 - t / 1000) ** 1.5
        adam.zero_grad(set_to_none=True)
        scores = min_distance(predict(a))
        with torch.no_grad():
            mask = scores > best_score
            best[mask] = a[mask]
            best_score[mask] = scores[mask]
        a.grad = torch.autograd.grad(-scores.sum(), a)[0]
        adam.step()
        with torch.no_grad():
            a.clamp_(1e-3, np.pi / 2 - 1e-3)
    with torch.no_grad():
        mask = min_distance(predict(a)) > best_score
        best[mask] = a[mask]
        return angle2pref(best).reshape(len(a), K, 2).cpu().numpy()


def solve_batch(keys, device, mapper=map):
    """Batch independent networks without sharing parameters or random streams."""
    torch.backends.cuda.matmul.allow_tf32 = False
    states = [init(*key) for key in keys]
    predict, optimizer = make_net(keys, device)
    ws = np.tile(directions(2), (len(keys), 1, 1))
    for target in checkpoints():
        steps = (target - states[0][0].mop.n) // K
        states = list(mapper(step, [(st, w, steps) for st, w in zip(states, ws)]))
        assert all(a.termina.nfe == a.mop.n == target for a, _ in states)
        if target < B:
            fs = np.array([a.pop.F for a, _ in states])
            ws = adjust(predict, optimizer, ws, fs, device)
    return [a.mop.result("UMOD", a.pop.X, a.pop.F, a.termina.nfe) for a, _ in states]
