"""Scalar matched-entry theorem and finite-precision gauge checks."""
from pathlib import Path
import math
import numpy as np
from certificate import peak, variant
from oracle import write_rows


def matched_gauge(a,b):
    """Choose identity/inner-swap and a real log gauge in permuted coordinates.

    Returns (inner_swap, d, minimized_gap). Set t1-t2=d after that swap.
    All entries must have positive, finite absolute value.
    """
    a,b = np.asarray(a),np.asarray(b)
    if a.shape != (2,2) or b.shape != (2,2):
        raise ValueError("requires a scalar 2x2 pair")
    if any(np.any(x==0) or not np.isfinite(x).all() for x in (a,b)):
        raise ValueError("requires finite, nonzero entries")
    x,y = np.log2(np.abs(a)),np.log2(np.abs(b))
    m = np.maximum(x[:,0,None]+y[0,None,:], x[:,1,None]+y[1,None,:])
    candidates=[]
    for h in (0,1):
        g = x[0,h]+y[1-h,1]-m[0,1]
        f = x[1,1-h]+y[h,0]-m[1,0]
        candidates.append((max(0.,(g+f)/2),h,(f-g)/2))
    gap,h,d=min(candidates)
    return h,d,gap


def verify_family(out):
    rows=[]
    for dtype in (np.float32,np.float64):
        p=np.finfo(dtype).nmant+1
        for q in [p-2,p-1,p,p+1,p+2,p+6]:
            z=dtype(2.)**(-int(q))
            a=np.array([[1,z],[z,1]],dtype=dtype)
            for d in range(-7,8):
                # Include nontrivial exterior powers; exact inverse shifts.
                row=np.array([-3,5])
                col=np.array([4,-2])
                t=np.array([d,0])
                aa=np.ldexp(a,t[None,:]-row[:,None])
                bb=np.ldexp(a,-t[:,None]-col[None,:])
                for inner in (0,1):
                    c=np.ldexp(variant(aa,bb,(0,inner,0)),row[:,None]+col[None,:])
                    pk=variant(aa,bb,(0,inner,0),peak)
                    gap=pk-peak(aa,bb,"")
                    rows.append(dict(dtype=np.dtype(dtype).name,p=p,q=q,d=d,inner_swap=inner,
                                     gap12=gap[0,1],gap21=gap[1,0],
                                     c12_over_z=float(c[0,1]/z),c21_over_z=float(c[1,0]/z)))
                    if inner==0 and q>=p+1:
                        assert c[0,1]==0 or c[1,0]==0
                    if inner==1 and d==0 and q>=p+1:
                        assert c[0,1]==c[1,0]==2*z and np.max(gap)==0
    write_rows(out/"gauge_sweep.csv",rows)


if __name__=="__main__":
    verify_family(Path(__file__).with_name("results"))
