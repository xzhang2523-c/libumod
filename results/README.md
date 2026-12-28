# Final benchmark

[Comparison plots](benchmark.pdf) · [Final populations](../data)

## Results

The benchmark uses 31 paired seeds for each of four methods. All 992 runs passed the front-distance check. Every solution lies within 0.005 of the analytical Pareto front or the normalized RE reference set. Repeated vectors count toward all metrics.

| Solutions | Problems | Mean and SD | Per run | Objective vectors | FE counts | Decisions and objectives |
|---:|:---|:---|:---|:---|:---|:---|
| 16 | [ZDT1](figures/ZDT1_16.png) · [ZDT2](figures/ZDT2_16.png) · [ZDT4](figures/ZDT4_16.png) · [RE21](figures/RE21_16.png) · [RE22](figures/RE22_16.png) | [Summary](summary_K16.csv) | [Metrics](per_run_K16.csv) | [Fronts](fronts_K16.csv) | [Budget](budget_K16.csv) | [JSONL](../data/K16.jsonl) |
| 24 | [DTLZ1](figures/DTLZ1_24.png) · [DTLZ2](figures/DTLZ2_24.png) · [DTLZ3](figures/DTLZ3_24.png) | [Summary](summary_K24.csv) | [Metrics](per_run_K24.csv) | [Fronts](fronts_K24.csv) | [Budget](budget_K24.csv) | [JSONL](../data/K24.jsonl) |

## Protocol

Each candidate evaluated on all objectives costs one FE. The first 40,000 FE include initialization. The [shared local search](../src/refine.py) uses the remaining 40,000 FE. All four methods return their last population directly.

- [Two objectives](../src/umod.py). UMOD uses MOEA/D with equally spaced preference angles. Every 4,000 FE it fits a neural front model and adjusts the angles by projected Adam. A child can replace at most one neighbor and must stay at least 0.001 from all remaining objective vectors. RE21 and RE22 use [fixed normalization](../src/re_unit.py) before selection.
- [Three objectives](../src/umod3d.py). UMOD uses differential evolution and coordinate search. It fits a radial model and updates preference directions every 4,000 FE starting at 8,000 FE, rounded down to full generations. The search checks separation in both objective space and unit directions. MOEA/D, NSGA-III and UMOD start from the same [simplex weights](../src/simplex.json). SMS-EMOA uses no weights.

The summaries report means and population standard deviations. Minimum distance uses all distinct index pairs. Spacing SD uses adjacent distances in two dimensions and nearest-neighbor distances in three. Covering radius uses the continuous analytical front or 1,000 normalized RE reference points. Hypervolume uses an all-ones reference point.

## Reproduction

Use Python 3.12 from the repository root. To verify all objectives, evaluation counts and metrics, then rebuild the report in `build/report/`, run

```sh
python -m pip install -r env/verification.txt
python benchmark.py report --pymoo
```

The problem determines the population size. ZDT and RE use 16 solutions (620 runs), and DTLZ uses 24 (372 runs). To run all four methods on DTLZ3 for 31 seeds, use

```sh
python -m pip install -r env/solver.txt
python benchmark.py run --problem DTLZ3 --workers 4
```

Use `python benchmark.py run --workers 4` for the full benchmark. Each invocation creates its own directory under `build/`. The two-objective solver uses CUDA when available. Use `--device cpu` for CPU execution. Numerical differences across platforms can change individual optimization trajectories.

The [LibMOON subset](../vendor/libmoon/headless.py) and [RE reference sets](../data/reference) include their respective licenses.
