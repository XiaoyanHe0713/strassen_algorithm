# Rebuilding and running the streamed multiplier

Run the commands from the top-level source directory that contains `systems.py`. The compiled path uses contiguous, nonempty binary64 matrices and a recognized OpenBLAS CBLAS symbol exported by NumPy's loaded library. NumPy wheels built with other BLAS implementations can run the independent Python evaluator, `kernel.multiply`. The native code calls the function pointer from the same loaded OpenBLAS library used by NumPy.

## Windows x86-64

The recorded build used Python 3.12.10, NumPy 2.5.4, threadpoolctl 3.6.0, and Zig 0.13.0. The following PowerShell commands use the virtual environment without changing the shell execution policy.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install numpy==2.5.4 threadpoolctl==3.6.0 ziglang==0.13.0 matplotlib
.venv\Scripts\python native/build.py --avx2
.venv\Scripts\python systems_check.py
.venv\Scripts\python bench.py --cpu 0 --rounds 9 --output results-rerun
.venv\Scripts\python systems_figure.py --dir results-rerun
```

Python discovers the compiler in the installed `ziglang` package. If the compiler is installed separately, supply its actual executable, for example `python native/build.py --zig C:/tools/zig/zig.exe --avx2`. The script compiles a freestanding C11 object with `-O3 -mavx2 -ffreestanding -fno-stack-protector` for `x86_64-windows-gnu` and links it with Zig's `lld-link`, `/dll /nodefaultlib /entry:DllMainCRTStartup`. The resulting library and the compiler cache live below `native/_build`. Omit `--avx2` on a machine lacking AVX2.

## Linux

With a C11 compiler and an OpenBLAS NumPy wheel, the corresponding commands are

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy threadpoolctl matplotlib
.venv/bin/python native/build.py
.venv/bin/python systems_check.py
.venv/bin/python bench.py --cpu 0 --rounds 9 --output results-rerun
.venv/bin/python systems_figure.py --dir results-rerun
```

The Unix build uses `$CC` or `cc` with `-std=c11 -O3 -fPIC -shared`. Add `--avx2` for an AVX2-capable x86 host. The archived execution and build checks were performed on Windows. For containers or job schedulers, replace CPU 0 with a permitted logical CPU. Omitting `--cpu` leaves process affinity at the operating system default and still limits OpenBLAS to one thread.

## Measurement and validation

`systems_check.py` checks exact integer products and a second execution after replacing the input values with normal variates. Its 54 cases include nondivisible inputs, one-row inputs, empty words, one-level words, and words of length two and three. Each native output is compared with direct multiplication and the independent Python mixed evaluator.

`bench.py` accepts a subset of case names after `--cases`. Use `--cases reference --rounds 3` for a quick smoke test. It records input seeds, round order, observed BLAS thread count, processor, affinity and BLAS symbol. The raw CSV records each method's time and position within a randomized round. The summary records quartiles and paired speedups. The pairs CSV lists the time ratios for all 15 unordered pairs of ABC permutations on each completely sampled shape, with pointwise order-statistic intervals. CPU frequency, thermal state, and competing operating-system load remain possible sources of variation.

Each prepared runner owns one contiguous arena, optional persistent padding arrays, and a writable result unless the caller supplies one. Setup, zeroing of persistent padding fringes, and output allocation occur before timed execution. Refilling padded input interiors and copying a cropped output back into a dense result occur within each timed execution. Integer `arena_bytes` and `padding_bytes` measure the exact array-storage reservation beyond the caller's A, B, C, excluding OpenBLAS internals, dispatch metadata, and the C call stack. NumPy's reference evaluator allocates its own result and temporaries inside each call. Bare CBLAS, NumPy's `matmul(out=C)`, and all native words share a preallocated output in each timing case.
