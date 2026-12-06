"""A concrete binary64 witness for the scalar exact-zero obstruction, and the expression each route computes."""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blockgap import OUT
from fill import Sym
from scalar_fill import ROUTES, float_run, sym_products

if __name__ == "__main__":
    za, zb = [[0, 0], [1, 1]], [[0, 1], [1, 1]]
    vals = [x / 10 for x in range(1, 10)]
    found = None
    for c, d, f, g, h in itertools.product(vals, repeat=5):
        A = [[0.0, 0.0], [c, d]]; B = [[0.0, f], [g, h]]
        outs = [float_run(A, B, r) for r in ROUTES]
        if all(C[0][0] != 0 or C[0][1] != 0 for C in outs):
            found = (A, B, outs); break
    A, B, outs = found
    print("witness A =", A, " B =", B, " (exact product row 0 is [0, 0])")
    for r, C in zip(ROUTES, outs):
        print(f"   swaps (row, inner, column) = {r}: computed row 0 = {C[0]}, row 1 = {C[1]}")
    print("classical row 1:", [A[1][0] * B[0][j] + A[1][1] * B[1][j] for j in (0, 1)])
    # which products survive at the zero outputs, per route
    names = {1: "a00", 2: "a01", 3: "a10", 4: "a11", 5: "b00", 6: "b01", 7: "b10", 8: "b11"}
    for r in ROUTES:
        sym = Sym(); prods = sym_products(sym, za, zb, r)
        inv_a = {v: k for k, v in sym.a.items()}; inv_m = {v: k for k, v in sym.m.items()}

        def show(x):
            if x == 0:
                return "0"
            s = "-" if x < 0 else ""
            x = abs(x)
            if x in names:
                return s + names[x]
            if x in inv_m:
                return s + "fl(" + show(inv_m[x][0]) + "*" + show(inv_m[x][1]) + ")"
            return s + "fl(" + show(inv_a[x][0]) + " + " + show(inv_a[x][1]) + ")"
        rs, ks, cs = r
        for (I, J), terms in OUT.items():
            i, j = I ^ rs, J ^ cs
            if i == 0:
                expr = [("+" if s > 0 else "-") + " " + show(prods[t]) for t, s in terms if prods[t] != 0]
                print(f"   route {r}: output c_0{j} is computed as  {' '.join(expr) if expr else '0'}")
