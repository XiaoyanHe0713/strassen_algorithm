# Limits of diagonal scaling in block Strassen multiplication

Read the [paper](paper/paper.pdf) or its [LaTeX source](paper/paper.tex). The [scalar companion](../scalar-scaling/) proves a positive result for one scalar-leaf step. Here a balanced step has four output blocks, and each must share a single choice of permutations and diagonal factors with the others.

For a fixed relabelling, the optimized excess of the largest intermediate monomial over the largest genuine dot-product term is given by a cycle calculation. Exactly 13,824 of the 2³² labelled dense binary level pairs at size 4 have positive optimal excess. These form six symmetry classes. At size 6, an explicit example retains one quarter of its input level spread under every balanced choice. Excess describes an intermediate-magnitude bound. The paper also gives a binary64 computation with 50 bits of excess in which every output rounds correctly.

## Reproduce the results

From this directory, the following standard-library check verifies the correctly rounded example, the padded operation counts and the sparse scaling example.

```sh
python code/review_checks.py
```

The main experiments use Python, NumPy and SciPy. The recorded release environment used Python 3.12.10. Install the pinned packages in a virtual environment, then run commands that read JSON from inside `code/`.

```sh
python -m pip install -r requirements.txt
cd code
python -I worked_example.py
python -I paper_checks.py twolevel.json
python test_float6_metric.py -v
```

The last command checks the exact-reference scoring used in Table 4, including ties between computed results. The [independent verification programs and referee note](verification/) document the exact dense enumeration, the sparse witness replay and corrections to the earlier draft. [Expected outputs](expected_output/) record the experiments listed below. The three scripts in [companion_checks](companion_checks/) independently check the scalar companion. For example, run `python companion_checks/check_tables.py ../scalar-scaling` from this directory.

To rebuild the paper, run `tectonic paper.tex` in [paper/](paper/), or use two passes of `pdflatex paper.tex`.

Many scripts start a pool of worker processes of a fixed size (4 to 12; the number is written in the
script). Random draws use fixed seeds. `search6.py` and `sample6.py` stop after a given wall-clock time,
so their results depend on the machine.

Measured run times on a 12-core desktop: `fill.py run` 1,932 s; one enumeration of all 864,000
relabellings of a 6×6 input about 30 s; `search6.py` thirty minutes by its argument. The other run times
were not recorded; the checks that were rerun to produce `expected_output/` each finished within a few
minutes.

### Vocabulary

The scripts were written before the paper's terminology settled.

| In the scripts | In the paper |
| --- | --- |
| route | relabelling |
| gap, peak gap | excess |
| gauge | scaling |
| half-swap, fixed formula | block-level variant, natural blocking |
| class | orbit under permutations of rows, inner index and columns |
| fill, fill-in | a structural zero of the product returned as a nonzero |
| level F / B / E (in `fill.py`) | fixed order / best order per block / best order per entry |
| P, Q, R | the three 4×4 patterns of Theorem 12 |

Indices are zero-based. A relabelling is printed as three pairs (rows, inner index, columns), each pair
giving the labels of the first and the second half; labels in the same position are partners.

## Where each statement of the paper is checked

Commands are run in `code/` with `python -I`. Expected output is in `expected_output/` unless a path is
given.

| Paper | Command | Expected output |
| --- | --- | --- |
| Table 1; counts of Section 2; flip symmetry; the six P/Q/R pattern classes | `paper_checks.py twolevel.json` | `paper_checks.txt` |
| Theorem 7 against a general linear program | `validate_cycle.py`; also the LP lines of `certify.py` and `verify6.py` | `certify.txt`, `verify6_a.txt` |
| Example 9 and the certificates quoted in Section 4.1 | `worked_example.py` | `worked_example.txt` |
| Theorem 11 (four levels, 864 exact certificates) | `certify.py` | `certify.txt` |
| Theorem 11 without the flip symmetry (1,728 relabellings) | `all_routes.py` | `all_routes.txt` |
| Theorem 12, the enumeration of 1,228,692 pairs | `twolevel.py OUT.json` | `code/twolevel.json` |
| Theorem 12, certificates, orbit sizes, distribution of the excess | `twolevel_certify.py twolevel.json`, `twolevel_failures.py twolevel.json` | `twolevel_certify.txt`, `twolevel_failures.txt` |
| Remark 13 (single-level changes, perturbations) | `twolevel_orbit_check.py` | `twolevel_orbit_check.txt` |
| Remark 14 (Winograd variant) | `winograd_check.py`, `all_routes.py`, `twolevel_failures.py twolevel.json` | `winograd_check.txt`, `all_routes.txt`, `twolevel_failures.txt` |
| Table 2 | `stats.py 3000` | `stats.txt` |
| Section 4.3, larger samples (175 and 34 of 72,000) | `pad_random.py SAMPLES STEPS`, part 1 | not kept, see below |
| Table 3, input of Theorem 11 | `floatcheck.py 20` (also 40, 64) | `floatcheck_20.txt`, `_40`, `_64` |
| Table 3, input of Example 9 | `twolevel_float.py 20` (also 40, 64, 100) | `twolevel_float_20.txt`, `_40`, `_64`, `_100` |
| Section 5, validation of the symbolic test | `fill.py validate` | `fill_validate.txt` |
| Proposition 16 | `scalar_fill.py`, `scalar_witness.py`, `scalar_orders.py` | `scalar_fill.txt`, `scalar_witness.txt`, `scalar_orders.txt` |
| Path criterion: 50 of 256 scalar pairs; 2,696 of 65,536 patterns of B | `sparse.py OUT.json` | `sparse.txt`, `code/sparse.json` |
| Theorem 17, the classification | `fill.py run fill.json`, then `fill_verify.py fill.json` (writes `fill_classes.json` next to its input) | `code/fill.json`, `code/fill_classes.json` |
| Theorem 17, statements 2 to 4 | `fill_query.py fill_classes.json` | `fill_query.txt` |
| The 14-entry example after Theorem 17 | `fill_one.py "[[0,0,1,1],[0,1,0,1],[0,1,1,0],[1,0,0,0]]" "[[1,1,1,1],[0,0,0,1],[0,0,0,1],[0,0,0,1]]" 60` | `fill_one_example.txt` |
| Theorem 18 | `verify6.py cand6_a.json` | `verify6_a.txt` |
| Section 6, search | `search6.py run 30 OUT.json`, `pick6.py OUT.json cand6_b.json`, `verify6.py cand6_b.json` | `code/search6_round1.json`, `code/cand6_b.json`, `verify6_b.txt` |
| Section 6, random families | `sample6.py MINUTES PROCESSES`, `exhaust6.py COUNT`, `family4.py` | `family4.txt`; the 6×6 counts were not kept, see below |
| Table 4 | `float6.py cand6_a.json 20` (also 40, 60); `float6.py cand6_b.json 100` (also 200) | `float6_a_20.txt`, `_40`, `_60`; `float6_b_100.txt`, `_200` |
| Section 7, split 3+1 for the 4×4 inputs | `pad6.py` | `pad6.txt` |
| Section 7, random 4×4 inputs and the search over 6,912 relabellings | `pad_random.py SAMPLES STEPS` | not kept, see below |
| Section 7, split 5+1 for the 22 obstructed 6×6 inputs | `rescue6.py search6_round1.json` | `rescue6.txt` |
| Section 7, splits 5+1 and 4+2 for the inputs of Table 4 | `pad_family.py cand6_a.json 1` (also `2`, and `cand6_b.json`) | `pad_a_1.txt`, `pad_a_2.txt`, `pad_b_1.txt`, `pad_b_2.txt` |
| Section 7, binary64 with the split 3+1 | `pad6_float.py "[[0,1,2],[3,4,5]]" "[[0,1,3],[2,4,5]]" "[[0,1,3],[2,4,5]]"` | `pad6_float.txt` |

Notes on reading the expected output:

- `verify6_b.txt` prints the search input rounded to integers and writes its smallest excess as `7/32`.
  The input has real exponents in [0, 1]; the fraction is only a rational approximation of 0.219064.
- `pad6_float.txt` has a column "with scaling" that equals 1 for L ≥ 64. The linear program returns an
  optimal scaling with a large common shift, which underflows. The paper quotes the column "without
  scaling".
- In `floatcheck_*.txt` and `twolevel_float_*.txt` the paper's Table 3 uses the best value per draw, after
  the extra random scalings.

### Numbers without a saved console log

These came from long or time-limited runs earlier in the project. The scripts and, where they exist, the
result files are here, but the console output was not written to a file:

- `fill.py run` and `fill_verify.py`: 1,228,692 pairs; 99,522 without a structural zero; 1,114,397 with
  an exact relabelling. The remaining counts can be read from the data files without repeating the run:
  `fill.json` lists the 14,773 pairs without an exact relabelling, and `fill_classes.json` has 4,584
  orbits with 11,223,536 labelled pattern pairs, of which 4,150 (`sym_B`) and 4,094 (`sym_E`) remain under
  the other two conventions.
- `pad_random.py`: 209 obstructed inputs among 144,000 random 4×4 inputs (175 and 34 in the two families),
  all with a relabelling of excess zero for the split 3+1; the search over the 6,912 relabellings of that
  split found no input with positive excess.
- `sample6.py` and `exhaust6.py`: 10 of 521 and 0 of 760 obstructed inputs in the two structured 6×6
  families, 1 of 180 unstructured inputs. `sample6.py` stops after a given time, so a rerun examines a
  different number of inputs.
- `search6.py`: twelve starts, thirty minutes, smallest excess between 0.11 and 0.22 of the spread at the
  end. `search6_round1.json` holds the twelve final inputs.

## The other scripts

Modules that the scripts above import: `blockgap.py` (Strassen's formulas, routed monomials, the general
linear program), `cyclegap.py` (ghost digraph, cycle enumeration, certificates), `probe.py` (Karp's
recurrence), `certify.py` (also holds the input of Theorem 11), `fill.py` and `sparse_float.py` (symbolic
test and binary64 evaluation of a Strassen step), `twolevel.py` (the 3,876 column-sorted 0/1 matrices),
`embed6.py`, `pad6.py` and `pad_family.py` (enumeration of the relabellings of 6×6 and padded inputs).

Exploration that led to the results, kept for the record:

| Script | Arguments | What it was |
| --- | --- | --- |
| `search.py` | `OUT.json N_UNIFORM N_OTHER` | first random search at 4×4 (`search_small.json`) |
| `adversary.py`, `adversary2.py`, `refine.py` | `OUT.json RESTARTS STEPS`; `OUT.json SECONDS N PROCESSES`; `OUT.json SECONDS` | first adversarial searches at 4×4 (`adversary.json`, `adversary2_n2.json`, `refine.json`) |
| `probe.py` | `N COUNT BUDGET` | sampled relabellings for larger blocks |
| `probe2.py` | none | first look at exact zeros and at two-level inputs |
| `sparse_float.py`, `sparse_actual.py` | `["PATTERN"]`; `OUT.json` | first binary64 experiments on exact zeros (`sparse_actual.json`) |
| `fill_bench.py` | none | cost estimate for `fill.py run` |
| `adversary6.py` | `STEPS SUBSET_SIZE` | first 6×6 search, superseded by `search6.py` |
| `validate.py` | `FILE.csv` | compares the solver with the scalar results of the companion paper; the CSV file is in the companion’s [results directory](../scalar-scaling/results/) |

Each script starts with a docstring that says what it computes.
