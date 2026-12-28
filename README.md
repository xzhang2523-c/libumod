<p align="center">
  <img src="assets/libumod.svg" width="104" alt="LibUMOD logo, eleven equally spaced dots forming a U">
</p>

<h1 align="center">LibUMOD</h1>

<p align="center">
  <strong>Official implementation of UMOD</strong><br>
  <a href="https://proceedings.neurips.cc/paper_files/paper/2024/hash/040d3b6af368bf71f952c18da5713b48-Abstract-Conference.html"><strong>Gliding over the Pareto Front with Uniform Designs</strong></a><br>
  Xiaoyuan Zhang, Genghui Li, Xi Lin, Yichi Zhang, Yifan Chen, and Qingfu Zhang<br>
  <strong>NeurIPS 2024</strong>
</p>

<p align="center">
  <a href="https://proceedings.neurips.cc/paper_files/paper/2024/file/040d3b6af368bf71f952c18da5713b48-Paper-Conference.pdf">Paper</a> ·
  <a href="src/umod.py">Solver</a> ·
  <a href="#benchmark-results">Results</a> ·
  <a href="results/README.md#reproduction">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  For any questions, please contact <a href="mailto:xzhang2523-c@my.cityu.edu.hk">xzhang2523-c@my.cityu.edu.hk</a>.
</p>

## Method

**UMOD** adjusts the preference angles $\Theta=(\theta_1,\ldots,\theta_K)$ to maximize the minimum pairwise distance on the predicted Pareto front $\widehat{F}$.

```math
\max_{\theta_1,\ldots,\theta_K}\quad\min_{i\ne j}
\left\Vert \widehat{F}(\theta_i)-\widehat{F}(\theta_j)\right\Vert_2.
```

[![Algorithm 1. UMOD with adaptive preference angles](assets/algorithm1.svg)](assets/algorithm1.tex)

## Benchmark results

We compare **MOEA/D, NSGA-III, SMS-EMOA and UMOD** on eight [LibMOON](https://github.com/xzhang2523-c/libmoon) problems. Each run uses **80,000 function evaluations** including initialization, with 40,000 for the solver and 40,000 for the same local search. The four methods start from identical populations for each seed.

[![DTLZ3 Pareto fronts for 24 solutions](results/figures/DTLZ3_24.png)](results/figures/DTLZ3_24.png)

*DTLZ3, seed 0. Red lines show the Pareto front. Blue rings mark the closest pair of solutions.*

### Comparison across eight problems

Each method returns **16 solutions** for two objectives (ZDT and RE) and **24 solutions** for three objectives (DTLZ). The table reports means over **31 paired seeds**. Select a problem to view its four fronts. Bold values and colored symbols mark the best unrounded mean in each column.

<table>
  <thead>
    <tr>
      <th>Problem</th>
      <th align="left">Method</th>
      <th align="right"><i>d</i><sub>min</sub> ↑</th>
      <th align="right">Spacing SD ↓</th>
      <th align="right">Covering radius ↓</th>
      <th align="right">HV ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="4"><a name="zdt1" href="results/figures/ZDT1_16.png">ZDT1</a><br><sub>16 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.05637</td><td align="right">0.05526</td><td align="right">0.12943</td><td align="right">0.62790</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.05665</td><td align="right">0.05525</td><td align="right">0.13108</td><td align="right">0.62785</td>
    </tr>
    <tr>
      <td>SMS-EMOA</td>
      <td align="right">0.09043</td><td align="right">0.01093</td><td align="right">0.06799</td><td align="right">0.63567</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.09270</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00258</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.05253</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.63620</strong></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="zdt2" href="results/figures/ZDT2_16.png">ZDT2</a><br><sub>16 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.09071</td><td align="right">0.00613</td><td align="right">0.05594</td><td align="right">0.30397</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.09073</td><td align="right">0.00612</td><td align="right">0.05598</td><td align="right">0.30397</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.08647</td><td align="right">0.02468</td><td align="right">0.09499</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.30485</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.09659</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00079</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.05014</strong></td><td align="right">0.30380</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="zdt4" href="results/figures/ZDT4_16.png">ZDT4</a><br><sub>16 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.05633</td><td align="right">0.05531</td><td align="right">0.12960</td><td align="right">0.62787</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.05664</td><td align="right">0.05526</td><td align="right">0.13112</td><td align="right">0.62786</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.08929</strong></td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.01083</strong></td><td align="right">0.06712</td><td align="right">0.63565</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right">0.07650</td><td align="right">0.01167</td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.06662</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.63607</strong></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="dtlz1" href="results/figures/DTLZ1_24.png">DTLZ1</a><br><sub>24 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.11132</td><td align="right">0.00496</td><td align="right">0.09352</td><td align="right">0.96622</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.11126</td><td align="right">0.00519</td><td align="right">0.09353</td><td align="right">0.96618</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.09426</td><td align="right">0.00836</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.09033</strong></td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.96644</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.11951</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00031</strong></td><td align="right">0.09529</td><td align="right">0.96620</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="dtlz2" href="results/figures/DTLZ2_24.png">DTLZ2</a><br><sub>24 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.19705</td><td align="right">0.05448</td><td align="right">0.27551</td><td align="right">0.34645</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.19708</td><td align="right">0.05453</td><td align="right">0.27487</td><td align="right">0.34645</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.14612</td><td align="right">0.06365</td><td align="right">0.31585</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.36731</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.30613</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00442</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.25149</strong></td><td align="right">0.35164</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="dtlz3" href="results/figures/DTLZ3_24.png">DTLZ3</a><br><sub>24 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.19053</td><td align="right">0.05272</td><td align="right">0.30381</td><td align="right">0.34513</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.16405</td><td align="right">0.06357</td><td align="right">0.29660</td><td align="right">0.34186</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.14467</td><td align="right">0.06419</td><td align="right">0.31713</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.36726</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.30606</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00502</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.25028</strong></td><td align="right">0.35163</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="re21" href="results/figures/RE21_16.png">RE21</a><br><sub>16 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.05446</td><td align="right">0.05877</td><td align="right">0.11918</td><td align="right">0.63928</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.05441</td><td align="right">0.05848</td><td align="right">0.11863</td><td align="right">0.63932</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.09013</td><td align="right">0.00905</td><td align="right">0.06000</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.64817</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.09517</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00139</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.05045</strong></td><td align="right">0.64807</td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="4"><a name="re22" href="results/figures/RE22_16.png">RE22</a><br><sub>16 pts</sub></th>
      <td>MOEA/D</td>
      <td align="right">0.06784</td><td align="right">0.04692</td><td align="right">0.13310</td><td align="right">0.51358</td>
    </tr>
    <tr>
      <td>NSGA-III</td>
      <td align="right">0.06795</td><td align="right">0.04691</td><td align="right">0.13316</td><td align="right">0.51366</td>
    </tr>
    <tr>
      <td><img src="assets/highlights/sms-emoa.svg" alt="SMS-EMOA" height="22" align="middle"></td>
      <td align="right">0.07663</td><td align="right">0.02586</td><td align="right">0.09228</td><td align="right"><img src="assets/highlights/sms-emoa-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.52393</strong></td>
    </tr>
    <tr>
      <td><img src="assets/highlights/umod.svg" alt="UMOD" height="22" align="middle"></td>
      <td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.09181</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.00396</strong></td><td align="right"><img src="assets/highlights/umod-mark.svg" width="11" height="11" alt="">&nbsp;<strong>0.05356</strong></td><td align="right">0.52289</td>
    </tr>
  </tbody>
</table>

[All 8 comparisons (PDF)](results/benchmark.pdf) · [Metrics and evaluation counts](results/README.md#results)

**Spacing SD** measures variation in Euclidean distances. For two objectives we sort by $f_1$ and use the 15 adjacent gaps. For three objectives we use each solution's nearest-neighbor distance.

**Covering radius** measures how far the least represented point on the reference front lies from the population. We use continuous ZDT and DTLZ fronts and 1,000 reference points per engineering problem. **HV** uses an all-ones reference point. Both RE objectives are normalized before optimization and scoring.

## Citation

### UMOD

If you find our code useful, please cite our paper.

[**Gliding over the Pareto Front with Uniform Designs**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/040d3b6af368bf71f952c18da5713b48-Abstract-Conference.html) · NeurIPS 2024 · [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/040d3b6af368bf71f952c18da5713b48-Paper-Conference.pdf)

```bibtex
@inproceedings{zhang2024gliding,
  title     = {Gliding over the {Pareto} Front with Uniform Designs},
  author    = {Zhang, Xiaoyuan and Li, Genghui and Lin, Xi and
               Zhang, Yichi and Chen, Yifan and Zhang, Qingfu},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {2215--2245},
  year      = {2024},
  doi       = {10.52202/079017-0072}
}
```

### LibMOON

Use [LibMOON](https://github.com/xzhang2523-c/libmoon) to compare multi-objective optimization algorithms on the same problems with shared evaluation metrics. If you use LibMOON in your experiments, please also cite the library paper.

[**LibMOON: A Gradient-based MultiObjective OptimizatioN Library in PyTorch**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html) · NeurIPS 2024, Datasets and Benchmarks Track · [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/03ce71224741e6596059b8680a62978b-Paper-Datasets_and_Benchmarks_Track.pdf)

```bibtex
@inproceedings{zhang2024libmoon,
  title     = {{LibMOON}: A Gradient-based {MultiObjective OptimizatioN} Library in {PyTorch}},
  author    = {Zhang, Xiaoyuan and Zhao, Liang and Yu, Yingying and Lin, Xi and
               Chen, Yifan and Zhao, Han and Zhang, Qingfu},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {2026--2044},
  year      = {2024},
  doi       = {10.52202/079017-0065}
}
```
