"""Plot paired timing ratios and their interquartile ranges from the raw trials."""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=Path(__file__).with_name("results"))
    args=parser.parse_args()
    with (args.dir/"timings_raw.csv").open(encoding="utf-8") as handle:
        raw=list(csv.DictReader(handle))
    with (args.dir/"timings_summary.csv").open(encoding="utf-8") as handle:
        summary={(r["case"],r["method"]):int(r["linear_total"]) for r in csv.DictReader(handle)}
    times={(r["case"],r["method"],int(r["trial"])):float(r["ms"]) for r in raw}
    def ratios(case,numerator,denominator):
        rounds=sorted(t for c,w,t in times if c==case and w==denominator)
        return [times[case,numerator,t]/times[case,denominator,t] for t in rounds]
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlelocation":"left","axes.titlesize":10})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.6,3.6),layout="constrained")
    colors=["#315270","#007968","#C26A32","#80558D"]
    for idx,(word,color) in enumerate(zip(("K","S","L","SS"),colors)):
        x=np.arange(3)+(idx-1.5)*.12
        quartiles=np.array([np.quantile(ratios(case,"gemm",word),[.25,.5,.75])
                            for case in ("square","large","largest")]).T
        ax.errorbar(x,quartiles[1],yerr=[quartiles[1]-quartiles[0],quartiles[2]-quartiles[1]],
                    color=color,fmt="o",ms=4.7,capsize=2,lw=1.2,label=word)
    ax.axhline(1,color="0.55",lw=.85,ls="--")
    ax.set(xticks=range(3),xticklabels=("768","1536","3072"),xlabel="Square side length",
           ylabel="Time of bare GEMM / time of word")
    ax.set_xlim(-.43,2.43)
    ax.set_title("(a)   Recursion depth and matrix size",fontweight="semibold",pad=8)
    ax.legend(frameon=False,ncols=4,loc="upper left",columnspacing=.7,handletextpad=.2)
    words=["".join(w) for w in permutations("ABC")]
    rects=[("inner","384 × 768 × 192","#16776F"),("wide","192 × 384 × 768","#B35C32")]
    for q,(case,label,color) in enumerate(rects):
        best=min(summary[case,w] for w in words)
        for idx,word in enumerate(words):
            low,med,high=np.quantile(ratios(case,word,"ABC"),[.25,.5,.75])
            y=5-idx+(0.13 if q==0 else -0.13)
            marker="D" if summary[case,word]==best else "o"
            bx.errorbar(med,y,xerr=[[med-low],[high-med]],color=color,fmt=marker,
                        ms=4.3,capsize=1.8,lw=1.1)
    bx.axvline(1,color="0.55",lw=.85,ls="--")
    bx.set(yticks=range(6),yticklabels=words[::-1],xlabel="Time of word / time of ABC")
    bx.set_ylim(-.55,6.65)
    bx.set_title("(b)   Shape and permutation",fontweight="semibold",pad=8)
    handles=[Line2D([],[],color=c,marker="o",ms=4,lw=0,label=l) for _,l,c in rects]
    bx.legend(handles=handles,loc="upper left",frameon=False,ncols=1,
              borderaxespad=.05,handletextpad=.0,labelspacing=.12)
    for axis in (ax,bx):
        axis.tick_params(length=3,width=.6)
    fig.savefig(args.dir/"timings_figure.png",dpi=240)
    plt.close(fig)


if __name__=="__main__":
    main()
