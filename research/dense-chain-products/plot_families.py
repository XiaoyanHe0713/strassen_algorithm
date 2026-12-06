"""Plot family-level speed ratios from the supplied-cap confirmation panel."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter


def plot(detail_path, output):
    detail = json.loads(detail_path.read_text())
    values = {n:detail[n]["progressive@0.0001"]["comparisons"]["fixed"]["family_ratios"]
              for n in ("512", "1024")}
    families = sorted(values["1024"],key=values["1024"].get)
    fig, ax = plt.subplots(figsize=(6.55,2.8), layout="constrained")
    ax.axvline(1, color="#555555", lw=1)
    for j,family in enumerate(families):
        a,b = values["512"][family],values["1024"][family]
        ax.plot([a,b],[j,j],lw=1,c="#bac5c7",zorder=1)
    for n,marker,color in (("512","o","#277f83"),("1024","s","#293752")):
        ax.scatter([values[n][f] for f in families],range(len(families)),
                   label=f"n = {n}",s=27,c=color,marker=marker,zorder=3)
    ax.set_xscale("log")
    ticks = [.5,.75,1,1.5,2,3,4,6]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in ticks]))
    ax.minorticks_off()
    ax.grid(axis="x",alpha=.14)
    ax.set_yticks(range(len(families)),[f.replace("_"," ") for f in families])
    ax.set_xlabel("Fixed five-product core time / progressive time")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False,loc="lower right",fontsize=8)
    for side in ("top","right","left"):
        ax.spines[side].set_visible(False)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detail",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(args.detail,args.output)
