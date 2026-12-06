"""Standalone checks for a 50-bit excess, the padding count and exact zeros.

Run with Python 3. No project files or external packages are needed.
Costs count scalar product evaluations, not block additions or permutation work.
"""
from itertools import product
from fractions import Fraction
from math import ldexp
from random import Random


# Signed, one-based block indices in row-major order. For each of the seven
# products give its left form, right form, and signed output destinations.
STRASSEN = (
    ((1, 4), (1, 4), (1, 4)),
    ((3, 4), (1,), (3, -4)),
    ((1,), (2, -4), (2, 4)),
    ((4,), (3, -1), (1, 3)),
    ((1, 2), (4,), (-1, 2)),
    ((3, -1), (1, 2), (4,)),
    ((2, -4), (3, 4), (1,)),
)


def coordinate(block):
    return divmod(abs(block)-1, 2)


def applicable(terms, rows, cols):
    return [block for block in terms
            if coordinate(block)[0] in rows and coordinate(block)[1] in cols]


def local_count(row_halves, inner_halves, col_halves):
    count = 0
    for u, v, w in STRASSEN:
        if (applicable(u, row_halves, inner_halves)
                and applicable(v, inner_halves, col_halves)
                and applicable(w, row_halves, col_halves)):
            count += 1
    return count


def padding_count(large, small, orientations):
    # The smaller half has genuine entries in its first 'small' positions.
    # Renumbering those positions independently in each axis preserves counts.
    def live(pos, large_half):
        return (0, 1) if pos < small else (large_half,)

    return sum(local_count(live(i, orientations[0]), live(k, orientations[1]),
                           live(j, orientations[2]))
               for i, k, j in product(range(large), repeat=3))


def check_local_identity():
    # For each local support, execute exactly the retained multiplications,
    # and compare unpadded outputs to a direct integer product.
    rng = Random(9701)
    for rows, inner, cols in product(((0,), (1,), (0, 1)), repeat=3):
        a = {(i,k): rng.randrange(1, 20) for i,k in product(rows,inner)}
        b = {(k,j): rng.randrange(1, 20) for k,j in product(inner,cols)}
        c = dict.fromkeys(product(rows,cols), 0)
        for u,v,w in STRASSEN:
            left, right = applicable(u,rows,inner), applicable(v,inner,cols)
            targets = applicable(w,rows,cols)
            if not left or not right or not targets:
                continue
            def form(terms, vals):
                return sum((1 if z>0 else -1)*vals[coordinate(z)] for z in terms)
            term = form(left,a)*form(right,b)
            for z in targets:
                c[coordinate(z)] += term if z>0 else -term
        assert all(c[i,j] == sum(a[i,k]*b[k,j] for k in inner) for i,j in c)
        expected = len(rows)*len(inner)*len(cols) - int(len(rows)==len(inner)==len(cols)==2)
        assert local_count(rows,inner,cols) == expected


def zero_row(a, b):
    # Natural labelling and the manuscript's left-to-right reconstruction.
    aa, ab, ac, ad = a
    be, bf, bg, bh = b
    m1 = (aa+ad)*(be+bh)
    m3 = aa*(bf-bh)
    m4 = ad*(bg-be)
    m5 = (aa+ab)*bh
    m7 = (ab-ad)*(bg+bh)
    return ((m1+m4)-m5)+m7, m3+m5


def high_gap_example():
    """The paper's P,Q pair, 100-bit spread, exact power-of-two magnitudes."""
    p = [[int(i==j) for j in range(4)] for i in range(4)]
    q = [[1,0,0,0],[0,1,1,0],[0,1,0,1],[0,0,1,1]]
    a = [[ldexp(1.,100*v) for v in row] for row in p]
    b = [[ldexp(1.,100*v) for v in row] for row in q]
    row,inner,col=(0,1,2,3),(0,2,1,3),(0,2,3,1)
    r,t=(0,0,0,-50),(-50,0,0,0)
    x=[[ldexp(a[row[i]][inner[k]],r[i]+t[k]) for k in range(4)] for i in range(4)]
    y=[[ldexp(b[inner[k]][col[j]],-t[k]) for j in range(4)] for k in range(4)]

    def form(mat, terms, i, j):
        values = []
        for z in terms:
            hi,hj = coordinate(z)
            v = mat[2*hi+i][2*hj+j]
            values.append(v if z>0 else -v)
        return values[0] if len(values)==1 else values[0]+values[1]

    c = [[0.]*4 for _ in range(4)]
    # Build the seven scalar entries at each within-block position. Reconstruct
    # in the exact left-to-right schedule of the manuscript, including M6's sign.
    for i,j in product(range(2),repeat=2):
        m=[]
        for u,v,_ in STRASSEN:
            m.append(form(x,u,i,0)*form(y,v,0,j) + form(x,u,i,1)*form(y,v,1,j))
        s1,s2,s3,s4,s5,s6,s7=m
        blocks=(((s1+s4)-s5)+s7, s3+s5, s2+s4, ((s1-s2)+s3)+s6)
        for slot,v in enumerate(blocks):
            hi,hj=divmod(slot,2)
            pi,pj=2*hi+i,2*hj+j
            c[row[pi]][col[pj]]=ldexp(v,-r[pi])

    eta=Fraction(0)
    for i,j in product(range(4),repeat=2):
        exact=sum(Fraction(a[i][k])*Fraction(b[k][j]) for k in range(4))
        assert c[i][j]==float(exact)
        eta=max(eta,abs(Fraction(c[i][j])-exact)/exact)  # positive operands
    return eta


if __name__ == "__main__":
    check_local_identity()
    print("27 local support configurations passed.")
    for large,small in [(3,1),(5,1),(4,2)]:
        counts = {padding_count(large,small,flags) for flags in product((0,1),repeat=3)}
        direct = (large+small)**3
        assert counts == {direct-small**3}
        print(f"{large}+{small}, all 8 orientations: {counts.pop()} scalar products, classical {direct}")

    a = [0.,0.,.1,.1]
    b = [0.,.1,.3,.9]
    raw = zero_row(a,b)
    scaled = zero_row(a,[b[0],2*b[1],b[2],2*b[3]])
    restored = (scaled[0],ldexp(scaled[1],-1))
    assert raw[0]==2.0**-56 and raw[1]==0 and restored==(0.,0.)
    print("First computed row on the manuscript's binary64 witness:")
    print("Original:",raw," / second B column doubled, then restored:",restored)
    print("P,Q family at L=100: all 16 entries correctly rounded;",
          "exact-reference eta =",float(high_gap_example()))
