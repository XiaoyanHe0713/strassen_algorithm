# LU inputs

`sources.json` records exact NIST download URLs, SHA-256 checksums of the gzip streams and contributor credits. NIST distributes Harwell–Boeing Release I for comparative numerical experiments. Its matrix records give no explicit redistribution license, so the reproduction script downloads the original files directly from NIST. [Collection record](https://math.nist.gov/MatrixMarket/collections/hb.html) · [NIST project credits](https://math.nist.gov/MatrixMarket/info.html)

From the directory containing `pipeline.py`, use the 20 archived panel snapshots for an offline replay:

```text
python pipeline_baseline.py
python pipeline_variants.py --sensitivity
```

To regenerate the operands independently, run the following commands. Use your chosen working directory in place of `my-run`. The new manifest belongs to this run, so small differences in the system BLAS do not invalidate the archived snapshots.

```text
python pipeline.py --fetch --cache my-run
python pipeline_baseline.py --frozen my-run/frozen --manifest my-run/results/pipeline_panels.csv --out my-run/results
python pipeline_variants.py --sensitivity --frozen my-run/frozen --manifest my-run/results/pipeline_panels.csv --out my-run/results
```

When no cache is supplied, new files are written under `pipeline-data/cache`. The source decimals are parsed into binary64, using the published matrix ordering. The symmetric matrix expands its lower triangle once. Both application matrices enter LU in their original units. Each update includes a copy of its pre-update trailing matrix and its then-current permutation. Pivot indices and panel offsets are zero-based. The CSV identifies each operand by SHA-256 over little-endian float64 entries in row-major order. Fast multiplication and GEMM use one BLAS thread. Bitwise reproduction of their answers also depends on the machine and BLAS.
