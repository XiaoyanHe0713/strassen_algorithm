"""Build the empirical exceedance plot from the stored per-pair measurements."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    results=Path(__file__).with_name("results")
    with (results/"scalar_trials.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if int(r["width"])==60]
    series=(("continuous-OI4","Continuous scaling, fixed route","#ac4c14","-"),
            ("dyadic-OI4","Dyadic scaling, fixed route","#c4883a","--"),
            ("constructive","Constructed route and scales","#007a77","-"),
            ("GEMM","Direct GEMM","#414d64",":"))
    fig,(ax,zoom)=plt.subplots(1,2,figsize=(7.15,2.4),gridspec_kw={"width_ratios":[1.36,1]})
    for axis,limits in [(ax,(-17.7,.35)),(zoom,(-16.9,-14.9))]:
        for method,label,color,style in series:
            values=np.array([float(r["eta_max"]) for r in rows if r["method"]==method])
            threshold=np.logspace(*limits,850)
            samples=(values[:,None]>=threshold[None,:]).mean(axis=0)
            axis.step(threshold,samples,where="post",label=label,color=color,ls=style,lw=1.45)
        axis.set(xscale="log",xlim=(10**limits[0],10**limits[1]),ylim=(-.015,1.02),
                 xlabel="Error threshold")
        axis.grid(alpha=.18)
        axis.spines[["right","top"]].set_visible(False)
        axis.tick_params(labelsize=8)
    ax.set_ylabel("Fraction at or above threshold",fontsize=8)
    ax.set_title("Full range",loc="left",size=9,fontweight="bold")
    zoom.set_title("Near machine precision",loc="left",size=9,fontweight="bold")
    ax.legend(loc="upper right",frameon=False,fontsize=6.6)
    fig.tight_layout()
    fig.savefig(results/"scalar_tail.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)

if __name__=="__main__":
    main()
