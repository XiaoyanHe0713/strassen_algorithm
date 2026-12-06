"""Rebuild accuracy and complexity figures from the included counts and trials."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from model import word_cost


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def make(root):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "savefig.facecolor":"white","figure.facecolor":"white"})
    # Exact costs for growing dimensions. No wall-clock extrapolation.
    fig,ax=plt.subplots(1,2,figsize=(8.1,3.25),layout="constrained")
    for word,factor,color,label in [("S",2,"#007f78","Strassen"),("L",3,"#b6422b","Smirnov"),
                                    ("ABC",12,"#354c89","Three rotations")]:
        bs=np.arange(1,41)
        ratios=[]
        for b in bs:
            n=int(b)*factor
            c=word_cost(word,(n,)*3)
            ratios.append((c.leaf_multiplies+c.leaf_additions+sum(c.linear))/(2*n**3-n**2))
        ax[0].plot(bs,ratios,label=label,color=color,lw=2)
        ns=[factor**d for d in range(1,13) if factor**d<=2**23]
        ratios=[]
        for depth,n in enumerate(ns,1):
            c=word_cost(word*depth,(n,)*3)
            ratios.append((c.leaf_multiplies+c.leaf_additions+sum(c.linear))/(2*n**3-n**2))
        ax[1].plot(ns,ratios,"o-",ms=3,color=color,label=label)
    for a in ax:
        a.axhline(1,color="#35424b",lw=.9,ls="--")
        a.grid(axis="y",alpha=.2)
    ax[0].set(title="One copy of the word",xlabel="Leaf side length b",ylabel="Scalar operations / classical")
    ax[1].set(title="Repeat the word to scalar leaves",xlabel="Compatible square side n",xscale="log",yscale="log")
    ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(root/"operation_regimes.png",dpi=190)
    plt.close(fig)

    data=read(root/"amplitude_trials.csv")
    words=["".join(w) for w in itertools.permutations("ABC")]
    sizes=[4,8,12,16,20]
    colors=["#b43f26","#db7440","#006b72","#329c8a","#394c85","#7373aa"]
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.5),sharey=True,layout="constrained")
    for ax,pat,title in zip(axes,["halves","independent_masks","alternating"],
                           ["Aligned halves","Independent placements","Alternating"]):
        for w,color in zip(words,colors):
            vals=[median(float(t["eta_max"]) for t in data if t["word"]==w and
                         t["pattern"]==pat and int(t["q"])==q) for q in sizes]
            ax.plot(sizes,np.log2(vals),marker="o",ms=2.5,lw=1.4,color=color,label=w)
        ax.set(title=title,xlabel="Amplification exponent q",xticks=[4,8,12,16,20])
        ax.grid(alpha=.2)
    axes[0].set_ylabel(r"$\log_2$ median worst-entry error $\eta$")
    axes[-1].legend(loc="upper center",frameon=False,ncol=2,fontsize=7)
    fig.savefig(root/"amplitude_response.png",dpi=190)
    plt.close(fig)

    data=read(root/"accuracy_spatial.csv")
    fig,axes=plt.subplots(2,2,figsize=(6.7,4.8),layout="constrained")
    for axrow,w in zip(axes,("ABC","BAC")):
        rows=[r for r in data if r["word"]==w]
        loc=np.array([(int(r["row"]),int(r["col"])) for r in rows])
        a=np.empty((24,24)); m=np.empty_like(a)
        a[tuple(loc.T)]=[float(r["eta"]) for r in rows]
        m[tuple(loc.T)]=[int(r["certified"]) for r in rows]
        im=axrow[0].imshow(np.log10(np.maximum(a,np.finfo(float).tiny)),vmin=-17,vmax=-8,cmap="viridis")
        axrow[1].imshow(m,cmap=ListedColormap(["#eeeeeb","#086c74"]),vmin=0,vmax=1)
        for ax in axrow:
            ax.axvline(11.5,lw=.7,color="#ae805c");ax.axhline(11.5,lw=.7,color="#ae805c")
            ax.set_xticks([0,11,23]);ax.set_yticks([0,11,23])
        axrow[0].set_ylabel(w+"  /  row")
    axes[0,0].set_title("Exact-reference entry error")
    axes[0,1].set_title("Certified entries in teal")
    for ax in axes[1]:
        ax.set_xlabel("Output column")
    fig.colorbar(im,ax=axes[:,0],label=r"$\log_{10}\eta_{ij}$",shrink=.8)
    fig.savefig(root/"spatial_support.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path(__file__).with_name("results"))
    make(p.parse_args().results)
