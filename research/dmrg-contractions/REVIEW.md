# Independent advisor review

Three AI advisors reviewed the student team's implementation independently. They reviewed the frozen Git objects, the manuscript and the underlying measurements. The verdicts apply to the reported experiments and their stated limits.

| Advisor | Verdict | Independent checks |
| --- | --- | --- |
| Computational mathematics | PASS | Recounted the 57 connected binary trees, expanded the 64 signed coefficients of the native Strassen formula, and reconstructed the paired replay and solver ratios. Confirmed the reference energies and when the forced kernel first ran. |
| Performance and experimental design | PASS | Recomputed the eight-block time-to-energy and active-sweep comparisons, the dense combined follow-up, the published TBLIS kernel screen and the GPU timing table. Checked the different search-cost conventions and the scope of the solver claims. |
| Reproducibility and presentation | PASS | Ran the six planner and kernel tests and the independent right-to-left and exact projected reference checks. Verified Git object hashes for the traces, GPU inputs and solver training data. Inspected the four-page PDF and the links to the archived results. |

The [reviewed research commit](https://github.com/XiaoyanHe0713/strassen_algorithm/commit/bda6256563ef1869da7beed2c3206374e680ee8b) includes the complete CPU study and the L4 and T4 measurements.

Colab assigned a Tesla T4 on the initial A100 request and later assigned the explicitly requested NVIDIA L4. On a further A100 request it reported that no GPU backend was available. An A100 high-RAM request remained unallocated and was canceled after the sessions panel confirmed there was no active runtime. The archive contains measurements only for the two devices that executed the replay.
