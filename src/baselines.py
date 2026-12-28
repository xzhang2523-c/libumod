"""MOEA/D, NSGA-III and SMS-EMOA with paired initial populations."""
from types import SimpleNamespace

import numpy as np
import torch
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.problem import Problem

from budget import B, DIMS, Budget, directions, finish_generation, initial, objectives, population
from headless import DTLZ1, DTLZ2, DTLZ3, MOEAD, ZDT1, ZDT2, ZDT4, neighborhood_selection, cross_sbx, mut_pm
from re_unit import RE21, RE22

PROBLEMS = {cls.__name__: cls for cls in (ZDT1, ZDT2, ZDT4, DTLZ1, DTLZ2, DTLZ3, RE21, RE22)}
torch.set_num_threads(1)


class Adapter(Problem):
    def __init__(self, model):
        self.lib = model
        super().__init__(n_var=model.n_var, n_obj=model.n_obj, xl=model.lbound, xu=model.ubound)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self.lib(x)


def solve(p, method, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    size = population(p)
    objective = PROBLEMS[p](n_var=DIMS[p], n_obj=objectives(p))
    model = Budget(objective, seed)
    if method == "MOEA/D":
        a = MOEAD(mop=model, ref_vec=directions(model.n_obj), n_neighbors=3)
        a.setup(args=SimpleNamespace(crossover="sbx"), max_gen=B // size - 1, pop_size=size)
        while a.termina.has_next:
            a.step()
        finish_generation(a, neighborhood_selection, cross_sbx, mut_pm)
        return a.mop.result(method, a.pop.X, a.pop.F, a.termina.nfe)
    if method == "NSGA-III":
        a = NSGA3(ref_dirs=directions(model.n_obj), pop_size=size, sampling=initial(p, seed))
    elif method == "SMS-EMOA":
        a = SMSEMOA(pop_size=size, sampling=initial(p, seed), n_offsprings=1, normalize=True)
    else:
        raise ValueError(method)
    problem = Adapter(model)
    a.setup(problem, termination=("n_eval", B), seed=seed, verbose=False)
    while model.n < B:
        off = a.ask()
        if off is None or not len(off):
            raise RuntimeError((p, method, seed, model.n))
        off = off[: B - model.n]
        a.evaluator.eval(problem, off)
        a.tell(infills=off)
    return model.result(method, a.pop.get("X"), a.pop.get("F"), a.evaluator.n_eval)
