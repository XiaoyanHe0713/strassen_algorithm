"""Rational audit of a dense matrix chain that loses a symmetry component.

Run with Python 3.10+. Every comparison of errors is rational. The printed
decimal relative errors are for readability only. All numbers in the experiment
remain well inside the binary32/binary64 exponent ranges.
"""
from fractions import Fraction
from functools import lru_cache
from collections import Counter
import json
import math


def power_two(k):
    return Fraction(2) ** k


@lru_cache(maxsize=None)
def rounded(x, bits):
    """Round an exact rational to nearest with ties to even, normal range."""
    if not x:
        return Fraction(0)
    x = Fraction(x)
    n, d = abs(x.numerator), x.denominator
    exp = n.bit_length() - d.bit_length()
    if abs(x) < power_two(exp):
        exp -= 1
    step = power_two(exp + 1 - bits)
    return round(x / step) * step


def mm(a, b, bits=None, kernel="exact_dot"):
    """Two by two, row-major, with an explicitly specified dot-product rule."""
    def dot(i,j):
        v = [a[2*i+k]*b[2*k+j] for k in range(2)]
        if bits is None:
            return sum(v)
        if kernel == "exact_dot":
            return rounded(sum(v),bits)
        if kernel == "separate":
            return rounded(sum(rounded(z,bits) for z in v),bits)
        if kernel in ("fma_forward","fma_reverse"):
            first, second = v if kernel == "fma_forward" else reversed(v)
            return rounded(rounded(first,bits) + second,bits)
        raise ValueError(kernel)
    return tuple(dot(i,j) for i in range(2) for j in range(2))


def error_squared(c, p):
    return sum((v-w)**2 for v,w in zip(c,p))/sum(v*v for v in p)


def fixed_tree_outputs(inputs, kernel):
    """Multiply all ordered trees once using their contiguous subchains."""
    @lru_cache(maxsize=None)
    def interval(i,j):
        if i == j:
            return (inputs[i],)
        return tuple(mm(a,b,24,kernel) for k in range(i,j)
                     for a in interval(i,k) for b in interval(k+1,j))
    return interval(0,len(inputs)-1)


def center(inputs, promoted, kernel):
    """Keep the first promoted center-out products wide, then switch once."""
    c = inputs[3]
    for step,(i,side) in enumerate(((4,"right"),(2,"left"),(5,"right"),
                                    (1,"left"),(6,"right"),(0,"left"),(7,"right"))):
        if step == promoted:
            c = tuple(rounded(v,24) for v in c)
        bits = 53 if step < promoted else 24
        c = mm(inputs[i],c,bits,kernel) if side=="left" else mm(c,inputs[i],bits,kernel)
    return tuple(rounded(v,24) for v in c)


def mixed_census(inputs, target):
    """Count every tree/precision labeling, combining equal interval states."""
    @lru_cache(maxsize=None)
    def interval(i,j):
        if i==j:
            return {(0,inputs[i]):1}
        counts=Counter()
        for k in range(i,j):
            for (lc,left),ln in interval(i,k).items():
                for (rc,right),rn in interval(k+1,j).items():
                    for bits in (24,53):
                        l=tuple(rounded(v,bits) for v in left)
                        r=tuple(rounded(v,bits) for v in right)
                        c=mm(l,r,bits)
                        counts[lc+rc+(bits==53),c]+=ln*rn
        return counts
    total,passed=Counter(),Counter()
    for (n_wide,c),count in interval(0,len(inputs)-1).items():
        c=tuple(rounded(v,24) for v in c)
        total[n_wide]+=count
        if error_squared(c,target)<=Fraction(1,10**8):
            passed[n_wide]+=count
    assert [total[i] for i in range(8)]==[429*math.comb(7,i) for i in range(8)]
    assert [passed[i] for i in range(8)]==[0,0,214,1227,2816,3236,1862,429]
    return [dict(wide=i,total=total[i],passed=passed[i]) for i in range(8)]


def audit():
    r, eps = power_two(-6), power_two(-26)
    a = ((1+r)/2,(1-r)/2,(1-r)/2,(1+r)/2)
    b = (Fraction(1),eps,eps,Fraction(-1))
    inputs = (a,a,a,b,a,a,a,a)
    p = inputs[0]
    for factor in inputs[1:]:
        p = mm(p,factor)
    lower2 = eps**2*(1+r**14)/(r**6+r**8+eps**2*(1+r**14))
    rescue=center(inputs,2,"exact_dot")
    assert rescue==tuple(rounded(v,24) for v in p)
    assert rescue==tuple(v*power_two(-27) for v in (261,253,-251,-259))
    assert tuple(c-v for c,v in zip(rescue,p))==tuple(v*power_two(-69) for v in (1,-1,-1,1))
    data = dict(r=str(r), epsilon=str(eps), exact_target=list(map(str,p)),
                symmetry_lower_bound=math.sqrt(lower2), modes={},
                exact_dot_mixed_census=mixed_census(inputs,p))
    for kernel in ("exact_dot","fma_forward","fma_reverse","separate"):
        out = fixed_tree_outputs(inputs,kernel)
        assert len(out)==429
        errs = [error_squared(c,p) for c in out]
        if kernel == "exact_dot":
            assert all(c[0]==-c[3] and c[1]==-c[2] for c in out)
            assert min(errs)==lower2
        assert min(errs) > Fraction(1,10**8)
        mixed = [error_squared(center(inputs,w,kernel),p) for w in range(8)]
        assert mixed[1]>Fraction(1,10**8) and mixed[2]<Fraction(1,10**8)
        data["modes"][kernel] = dict(
            tree_count=len(out), distinct_matrices=len(set(out)),
            min_error=math.sqrt(min(errs)), max_error=math.sqrt(max(errs)),
            center_errors=[math.sqrt(v) for v in mixed])
    return data


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
