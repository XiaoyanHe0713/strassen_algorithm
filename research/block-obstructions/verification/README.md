# Independent checks on the block manuscript

The [referee note](referee.pdf) and [its LaTeX source](referee.tex) review the **received draft**. The [revised paper](../paper/paper.pdf) incorporates the corrections. The programs here use independent implementations of the seven products and their routes.

| Check | What it establishes |
| --- | --- |
| [Standard-library examples](../code/review_checks.py) | At a certified 50-bit excess, one dense example gives 16 correctly rounded entries. Doubling one column removes the sparse witness's spurious nonzero. Local support enumeration gives the retained multiplication counts 63, 215 and 208 for splits 3+1, 5+1 and 4+2. |
| [Dense classification](audit.py) and [integer feasibility test](audit.c) | Tries the 1,228,692 symmetry representatives against the saved failure list, checks the thresholds on the failures, and independently computes the orbit sizes. It also cross-checks the saved sparse class sizes and witness counts. |
| [Cycle-mean enumeration](check.c) | Rebuilds the directed terms from the seven products and enumerates 864 and 864,000 excess-equivalent routes for the four-level and size-six examples. The [reference histogram](check-results.txt) reports each excess in units of 1/2,520 of the exponent unit used by the program. |
| [Sparse witness replay](sparse_run.py) and [binary64 evaluator](sparse.c) | Replays the saved 4,584 classes under fixed, block-adaptive and entry-adaptive addition orders. The complementary symbolic classification has a separate driver, [fill.py](../code/fill.py). |
| [Classical error check](rounding.py) | Recomputes the ten classical size-six errors using rational differences and shows the effect of rounding the reference product before subtraction. |

From this directory, build the auxiliary programs with a C11 compiler. Use IEEE binary64 arithmetic, round to nearest, with contraction and reassociation disabled for the sparse checks. On Linux with GCC or Clang:

```sh
cc -std=c11 -O2 -ffp-contract=off -fPIC -shared audit.c -o audit.so
cc -std=c11 -O2 -ffp-contract=off -fPIC -shared sparse.c -o sparse.so
cc -std=c11 -O2 check.c -o check
./check
python audit.py
python sparse_run.py
python rounding.py
```

On macOS use `-dynamiclib` and the suffix `.dylib`. On Windows the equivalent Zig commands use `zig cc`, `-shared`, and the suffix `.dll` for the two libraries. Use `check.exe` for the standalone program. The Python drivers require NumPy. The exact feasibility and sparse witness loops can take several minutes.
