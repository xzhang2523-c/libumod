"""Build the benchmark PDF and Pareto front plots from audited CSVs."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from geometry import curve
from score import METRICS
from style import INK, TEAL, BLUE, SOFT, RED, PdfPages, mpl, plt, rule, text
from reference import reference
from budget import B, DIMS, METHODS, POPULATIONS, SEEDS, population
from refine import EXTRA

SETTINGS = [(p, population(p)) for p in DIMS]
REFS = {p: reference(p) for p in ("RE21","RE22")}
COLORS = ("#1873CE","#8551BA","#BA500F","#00806D")


def load(name):
    for k in POPULATIONS.values():
        with open(f"{name}_K{k}.csv", encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def dataset():
    def key(row):
        return row["problem"], int(row["population"]), row["method"]

    summary = {key(r): r for r in load("summary")}
    # Each panel shows seed 0 alongside summary statistics across all seeds.
    pairs = {
        key(r): [int(r["closest_i"]) - 1, int(r["closest_j"]) - 1]
        for r in load("per_run") if int(r["seed"]) == 0
    }
    points = defaultdict(list)
    for r in load("fronts"):
        if int(r["seed"]) == 0:
            points[key(r)].append([float(r[c]) for c in ("f1", "f2", "f3") if r[c]])
    return summary, pairs, {k: np.asarray(f) for k, f in points.items()}


def panel3(ax,p,f,pair,lim):
    ax.set_proj_type("ortho")
    ax.set_box_aspect((1,1,1), zoom=.94)
    ax.computed_zorder = False
    ax.view_init(elev=24,azim=35)
    if p == "DTLZ1":
        for t in np.linspace(0,.5,11):
            for j in range(3):
                v = np.roll([[t,0,.5-t],[t,.5-t,0]],j,axis=1)
                ax.plot(*v.T, color=RED, alpha=.66, lw=.65)
    else:
        a,b = np.meshgrid(*[np.linspace(0,np.pi/2,81)]*2)
        ax.plot_wireframe(np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b),
                          rstride=8,cstride=8,color=RED,alpha=.64,lw=.6)
    for j,axis in enumerate((ax.xaxis,ax.yaxis,ax.zaxis)):
        axis.set_ticks([lim/2] if j==1 else [0,lim/2,lim])
        axis.set_label_text(f"$f_{j+1}$",fontsize=11)
        axis.labelpad = -4
        axis.set_pane_color((.975,.98,.99,.35))
        axis._axinfo["grid"].update(color="#d8e0ea",linewidth=.5)
    ax.tick_params(labelsize=8,pad=-3)
    ax.set(xlim=(0,lim*1.05),ylim=(0,lim*1.05),zlim=(0,lim*1.05))
    ax.scatter(*f.T,s=24,c=INK,depthshade=False,edgecolors="white",lw=.4,zorder=5)
    ax.scatter(*pair.T,s=86,facecolors="none",edgecolors=BLUE,depthshade=False,lw=1.2,zorder=6)


def panel2(ax,p,f,pair,lim):
    ax.set_aspect("equal",adjustable="box")
    if p in REFS:
        ax.scatter(*REFS[p].T,s=4,c=RED,lw=0,zorder=2)
    else:
        ax.plot(*curve(p,np.linspace(0,1,501)).T,color=RED,lw=1.6)
    ax.scatter(*f.T,s=24,c=INK,edgecolors="white",lw=.42,zorder=4)
    ax.scatter(*pair.T,s=89,facecolors="none",edgecolors=BLUE,lw=1.3,zorder=5)
    ax.set(xlim=(-.04,1.04),ylim=(-.04,lim+.04),xticks=np.linspace(0,1,5),
           yticks=np.linspace(0,lim,5),xlabel="$f_1$",ylabel="$f_2$")
    ax.tick_params(length=3,labelsize=9,colors=SOFT)
    ax.grid(color="#e2e8ef",lw=.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#8795a6")


def page(tables,p,k):
    stats, pairs, points = tables
    summary = [stats[p,k,m] for m in METHODS]
    three = p.startswith("D")
    lim = .5 if p=="DTLZ1" else 1
    peak = max(points[p,k,m].max() for m in METHODS)
    if peak>lim*1.035:
        lim = np.ceil(peak*10)/10
    fig = plt.figure(figsize=(14,8.6),facecolor="white")
    text(fig,.04,.945,p,24,TEAL,True)
    budget = f"{B+EXTRA:,}"
    text(fig,.96,.945,f"{k} solutions    /    {budget} FE    /    {SEEDS} seeds",12,SOFT,ha="right")
    rule(fig,.9,True)
    text(fig,.045,.867,"Normalized objectives" if p in REFS else "Objective space",14,bold=True)
    ref = "1,000 reference points" if p in REFS else "true Pareto front"
    text(fig,.955,.867,f"Seed 0     /     Red: {ref}     /     Black: attained solutions     /     Blue rings: closest pair",
         11,SOFT,ha="right")
    for i, name in enumerate(METHODS):
        x = .154+.231*i
        f = points[p,k,name]
        pair = f[pairs[p,k,name]]
        if three:
            ax = fig.add_axes([x-.116,.457,.232,.39],projection="3d")
            panel3(ax,p,f,pair,lim)
        else:
            ax = fig.add_axes([x-.084,.51,.18,.31])
            panel2(ax,p,f,pair,lim)
        text(fig,x,.419,f"({chr(97+i)}) {name}",13,INK,True,"center")
    rule(fig,.382,True)
    text(fig,.045,.346,"Paired comparison",15,bold=True)
    text(fig,.955,.346,"Mean (population SD) across 31 seeds",12,SOFT,ha="right")
    rule(fig,.31)
    text(fig,.05,.281,"Method",11,bold=True)
    xs = [.246,.410,.576,.729,.884]
    for x,head in zip(xs,[r"$d_{\min}$ ↑","Nearest-neighbor SD ↓" if three else "Adjacent SD ↓",
                           "Covering radius ↓","HV ↑","PF check"]):
        text(fig,x,.281,head,11,bold=True,ha="center")
    rule(fig,.255)
    for i,r in enumerate(summary):
        y = .225-i*.049
        text(fig,.05,y,METHODS[i],12)
        for x,key in zip(xs,METRICS):
            v,sd = float(r[key+"_mean"]),float(r[key+"_sd"])
            opt = max if key in ("min_distance","HV") else min
            best = v==opt(float(q[key+"_mean"]) for q in summary)
            text(fig,x,y,f"{v:.5f} ({sd:.5f})",10.8,COLORS[i] if best else INK,best,"center")
        text(fig,xs[-1],y,f"{r['passed']} / {SEEDS}",11,TEAL if int(r["passed"])==SEEDS else RED,True,"center")
    rule(fig,.047,True)
    return fig


if __name__ == "__main__":
    mpl.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "pdf.fonttype":42})
    tables = dataset()
    Path("figures").mkdir(exist_ok=True)
    with PdfPages("benchmark.pdf") as out:
        for problem, k in SETTINGS:
            fig = page(tables, problem, k)
            out.savefig(fig)
            fig.savefig(f"figures/{problem}_{k}.png", dpi=150)
            plt.close(fig)
