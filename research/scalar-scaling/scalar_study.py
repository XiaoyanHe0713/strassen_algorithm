"""Same exact reference for all preprocessing protocols on graded scalar pairs."""
from pathlib import Path
from certificate import VARIANTS, peak, variant
import numpy as np

from gauge_lp import select_gauge, exact_peak_ratio, multiply_gauged, magnitude_fractions
from exponent_gauge import select_exponent_gauge, multiply_exponent_gauged
from kernel import multiply
from oracle import errors, exact_reference, write_rows
from scaling import scale_pair


def run(out):
    rows=[]
    methods=("GEMM","raw-S","dyadic-OI4","continuous-OI4","constructive","exponent-only",
             "dyadic-OI4-search","continuous-OI4-search","continuous-OIO-sort","continuous-IO-sort")
    for width in (0,8,24,60):
        for i in range(128):
            rng=np.random.default_rng(473000+i)
            signs=rng.choice([-1.,1.],size=(2,2,2))
            fractions=rng.uniform(.5,1.,size=(2,2,2))
            a,b=np.ldexp(signs*fractions,rng.integers(-width,width+1,size=(2,2,2)))
            reference=exact_reference(a,b)
            for method in methods:
                ratio=""
                route=""
                if method in ("constructive","exponent-only"):
                    if method=="constructive":
                        plan=select_gauge(a,b)
                        z=multiply_gauged(a,b)
                    else:
                        plan=select_exponent_gauge(a,b)
                        z=multiply_exponent_gauged(a,b)
                    exact=exact_peak_ratio(a,b,plan)
                    assert (exact<=2 if method=="constructive" else exact<4)
                    ratio=float(exact)
                elif method.endswith("-sort"):
                    av,bv=magnitude_fractions(a),magnitude_fractions(b)
                    x=[r[0]/r[1] for r in av]
                    y=[bv[1][j]/bv[0][j] for j in range(2)]
                    bits=(int(x[1]<x[0]),0,int(y[1]>y[0]))
                    route="".join(map(str,bits))
                    plan=scale_pair(a,b,method.split("-")[1],mode="ballard")
                    z=plan.restore(variant(plan.a,plan.b,bits))
                elif "OI4" in method:
                    mode="dyadic" if method.startswith("dyadic") else "ballard"
                    plan=scale_pair(a,b,"OI"*4,mode=mode)
                    if method.endswith("search"):
                        classical=peak(plan.a,plan.b,"")
                        def score(bits):
                            return np.max(variant(plan.a,plan.b,bits,peak)-classical),bits
                        bits=min(VARIANTS,key=score)
                        route="".join(map(str,bits))
                        z=plan.restore(variant(plan.a,plan.b,bits))
                    else:
                        z=plan.restore(multiply(plan.a,plan.b,"S"))
                else:
                    z=multiply(a,b,"" if method=="GEMM" else "S")
                eta,fro=errors(z,reference)
                rows.append(dict(width=width,seed=473000+i,method=method,
                                 eta_max=eta.max(),fro=fro,exact_peak_ratio=ratio,search_route=route))
    write_rows(out/"scalar_trials.csv",rows)
    for width in (0,8,24,60):
        for method in methods:
            rr=[r for r in rows if r["width"]==width and r["method"]==method]
            e=[r["eta_max"] for r in rr]
            print(width, method, "%.3g / %.3g"%(np.median(e),max(e)),
                  max(r["exact_peak_ratio"] for r in rr))


if __name__=="__main__":
    run(Path(__file__).with_name("results"))



