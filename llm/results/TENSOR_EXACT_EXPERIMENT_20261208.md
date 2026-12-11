# RTX 5070 Ti GPU Gate Results — Exact-Leaf WMMA (2026-12-08)

- **GPU / Driver / Toolchain:** NVIDIA GeForce RTX 5070 Ti (SM 12.0, 70 SMs, 49,152 B static shared mem/block), WDDM Driver `621.40` (CUDA UMD `13.5`), CUDA Toolkit `13.2.86` (`nvcc -O3 -arch=sm_120 -std=c++20 -DHTRC_VALIDATE -DHTRC_BUDGET=8 -Xcompiler=/MD`), MSVC BuildTools 18 (`x64`).
- **Compile fix applied to `bench.cu`:** replaced device-only `-CUDART_INF_F` in host functions `compare()` and `run_case()` with `-std::numeric_limits<float>::infinity()`. Zero changes to `exact_leaf_wmma.cuh` or `far_attention.cu`.
- **Raw log:** `exact-wmma-results.txt`.

## SASS & Resource Verification (`cuobjdump --dump-sass`)

| Kernel | Regs | Static Shared (B) | `HMMA` | `LDSM` | `FFMA` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `exact_leaf_split` (SIMT baseline) | 61 | 16,384 | 0 | 0 | 85 |
| `exact_leaf_wmma<false>` (`WMMA_QK`) | 72 | 41,584 | 4 | 4 | 334 |
| `exact_leaf_wmma<true>` (`WMMA_QK_PV`) | 72 | 41,584 | 8 | 7 | 206 |

Tensor Core `HMMA` / `LDSM` instructions were verified in SM 12.0 SASS for both WMMA candidates.

## Parity & Speed Results (`iters=100`, 9 alternating batches)

All 5 cases **PASSED** both SIMT-parity and independent FP64 CPU oracle numerical gates.

| Case | Tokens | Opened | Split | $\lambda$ | SIMT median (µs) | WMMA_QK median (µs) | WMMA_QK_PV median (µs) | Speedup QK | Speedup QK_PV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (sparse) | 509 | 8 | 4 | 0 | **10.7312** | 16.7165 | 16.1795 | 0.6420x | 0.6633x |
| 1 (dense) | 8,205 | 8 | 4 | 0 | **11.5037** | 16.0509 | 16.4653 | 0.7167x | 0.6987x |
| 2 | 32,781 | 32 | 4 | 0.05 | **15.2915** | 27.7533 | 27.0717 | 0.5510x | 0.5649x |
| 3 | 32,781 | 128 | 4 | 0 | **29.6083** | 85.4966 | 84.3181 | 0.3463x | 0.3512x |
| 4 | 40,973 | 513 | 1 | 1 | **124.5158** | 507.7216 | 505.0928 | 0.2452x | 0.2465x |

## Verdict: **REJECTED**

Both `WMMA_QK` and `WMMA_QK_PV` fail the README speed gate (`>= 10%` faster than SIMT at 8 opened leaves) by a wide margin: they are **1.40× to 4.08× slower** than `exact_leaf_split` across every tested shape (`8..513` opened leaves).

Root causes visible in `RESOURCES` and kernel structure:
1. **Shared-memory occupancy collapse:** 41,584 B/block limits residency to 1–2 CTAs/SM vs 16,384 B/block for SIMT.
2. **Scalar global loads & extra barriers:** `exact_leaf_wmma` performs per-element scalar `__half` loads (`p.k[ix]`, `p.v[ix]`) into `kt`/`vt` without `uint4` 128-bit vectorization or double-buffering, plus 8-warp split-K shared-memory writeback and serial `d < 16` reduction.
3. **50% wasted M-dimension:** `G=8` GQA heads padded into `M=16` WMMA tiles wastes half of Tensor Core throughput while the workload remains memory/synchronization-bound at single-position decode.

Keep the vectorized double-buffered SIMT `exact_leaf_split` kernel; do not integrate `exact_leaf_wmma` into production Strata.
