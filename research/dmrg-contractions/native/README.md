# CPU kernels for the recorded bond updates

The C11 backend implements classical multiplication and one level of Strassen with the same FP64 AVX2/FMA microkernel. It forms signed input sums while packing panels and applies signed updates directly to the output quadrants. Each active row worker needs 96 KiB of panel memory. The Python calls allocate the returned matrix. Ordinary matrix multiplication uses the OpenBLAS loaded by NumPy. The optional streamed comparator uses the [earlier native implementation](../../history/the-price-of-fewer-products/native/), which forms whole sums outside BLAS and reuses its product buffer.

From the DMRG project directory, on an x86 CPU with AVX2 and FMA, build the local kernels and replay the traces:

```sh
python native/build.py
python kernel_screen.py traces/ising.npz traces/heisenberg.npz --threads 1 4 --rounds 11 --output local-kernel-screen.csv
```

On Windows the build script accepts `--zig PATH` or discovers the installed `ziglang` package. On Linux and macOS x86 it uses `CC` or `cc`. To reproduce the extra archived streamed comparison, build the earlier native library using its guide, set `STREAM_DLL` to its full path if it was built outside its default directory, and add `--streamed`.

Both the four-step uncombined route and the route with its two precomputed environment–operator contractions use real intermediate values, reconstructed from the first recorded vector at each bond. Modes are flattened to contiguous matrices before kernel screening. Each call times the native or BLAS execution and the public Python entry-point overhead. The packed implementations allocate their output; the streamed comparator reuses its output and workspace. The randomized trial order and repetition count are recorded in the CSV. The whole-network replays also include layout conversion and use the full stored sequence of inputs. A node timing alone does not establish a solver-level speedup.

On the Intel Core Ultra 9 386H run, both independent processes used NumPy 2.5.4 and OpenBLAS 0.3.34.106.0. Of 32 model/node/thread groups, 20 had even dimensions on all three GEMM axes. Fused rank seven beat its matched classical microkernel in 14 eligible groups in both processes. It beat OpenBLAS in one eligible group in both. The prepared streamed implementation was the fastest contender for two one-thread Heisenberg nodes across both processes. On the uncombined left contraction it was 1.40× and 1.47× as fast as OpenBLAS; on the combined left application it was 1.15× and 1.14× as fast. OpenBLAS won every four-thread group in both processes. The largest measured relative Frobenius error against OpenBLAS over the local kernel screen was 1.18 × 10⁻¹⁵. [First process](../results/kernel-screen.csv) · [Independent repeat](../results/kernel-screen-repeat.csv)

## Published TBLIS-Strassen reference

The external comparison targets the authors’ [2017 implementation](https://github.com/flame/tblis-strassen/tree/6e929ab34c366c4ec6804ad2bf7cae4b84ee81ab). The driver sends the actual dense tensor strides, labels and reference values. It measures classical tensor contraction and the authors’ fused one-level formula with the same locally built library, out of process. Setup and input transfer occur before each set of timed native calls. Both methods clear their output and execute the authors’ accumulation convention, `C += A * B` with beta equal to one. That common output clear is timed. Relative errors are checked against the NumPy-generated intermediate before recording the results.

The published fused formula was faster than the matched TBLIS classical contraction at 5 of 20 eligible node/thread groups by median over eleven randomized paired rounds. Its largest gains occurred at one thread on the cached left (1.144×) and right (1.099×) applications for Heisenberg. The one four-thread median win was 1.012× on the uncombined Heisenberg left contraction. These ratios compare the two original direct tensor kernels; they include their internal block scattering and packing. The largest observed relative Frobenius difference from the reference was 1.95 × 10⁻¹⁵. [All 572 timed calls or batches](../results/upstream-screen.csv)

In a POSIX toolchain with GCC, G++, GFortran and GNU Make, unpack the upstream commit with LF line endings. The local Windows build used an isolated Cygwin installation and GCC 14.4. The explicit `limits` header supplies a standard-library include that the original compiler provided transitively. The following commands build the helper dependency, static library and trace driver. Run them in the upstream source directory:

```sh
./configure --disable-shared --enable-config=sandybridge CFLAGS=-O2 CXXFLAGS="-O2 -std=gnu++11"
make -C src/external/tci -j4
make -j4 CXXFLAGS="-O2 -std=gnu++11 -include limits" lib/libtblis.la
./libtool --mode=link g++ -std=gnu++11 -O2 -include limits -fopenmp -I. -Isrc -Isrc/util -Isrc/external/tci -Isrc/external/tci/tci /path/to/dmrg-contractions/native/upstream_bench.cpp lib/libtblis.la -o upstream_bench
```

From the DMRG project directory:

```sh
python upstream_screen.py /path/to/upstream_bench traces/ising.npz traces/heisenberg.npz --threads 1 4 --rounds 11 --output local-upstream-screen.csv
```
