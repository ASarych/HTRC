# RTX 5070 Ti GPU Gate A Results — Strata Native Triangle RT Overlap (2026-12-08)

- **GPU / Driver / Toolchain:** NVIDIA GeForce RTX 5070 Ti (`cc=12.0`, `concurrentKernels=1`), WDDM Driver `621.40` (CUDA UMD `13.5`), CUDA Toolkit `13.2.86`, NVIDIA OptiX `v9.0.0` headers ((SDK installation path omitted)), MSVC BuildTools 18 (`x64`).
- **Build & bug fixes applied to `bench.cu` (zero changes to `device.cu` or `far_attention.cu`):**
  1. Renamed internal macro temporaries in `CU`/`OX`/`BL` (`_cu_e`, `_ox_e`, `_bl_e`) to fix `auto e = (cudaEventCreate(e))` variable shadowing in `Trial::Trial()`.
  2. Added `cudaStreamSynchronize(nullptr)` inside `Buffer::fill()` (explicitly outside timed regions) to fix a race between default-stream `cudaMemset` poisoning (`0x55`) and `cudaStreamNonBlocking` streams `m`/`r`/`join`.
  3. Linked `-ladvapi32` on Windows for `optix_stubs.h` (`RegQueryValueExA`/`RegCloseKey`).
- **Raw log:** `overlap-results.txt` (`repetitions=21`, GPU idle — no other GPU processes running).

## Static Geometry & Parity Gate

- **BVH build:** `16,384` triangles, `build_sync_ms = 0.5819 ms`, `gas_bytes = 1,018,368 B`, `vertices_bytes = 589,824 B`.
- **Parity:** `PASS` across all 24 cases and all 6 modes (100% ray ID parity vs CPU cell oracle + bitwise-identical foreground outputs).

## Overlap Gate Summary (Threshold: `joined <= 3%`, `main <= 3%`, `p90 <= 5%`)

**0 / 24 cases passed Gate A for OptiX RT.**

| Foreground Work | Batch | Rays | `main` join (µs) | `parallel_rt` join (µs) | **RT joined overhead** | **RT main overhead** | **RT p90 overhead** | `parallel_cuda_grid` joined overhead | `main` / `par_rt` / `par_cuda` wall (µs) | Gate A (RT) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `strata_exact` (8 leaves) | 1 | 64 | 15.65 | 21.06 | **+34.56%** | +24.01% | +21.74% | +14.93% | 67.5 / 111.1 / 78.0 | **FAIL** |
| `strata_exact` (8 leaves) | 1 | 512 | 15.62 | 21.02 | **+34.63%** | +24.26% | +21.20% | +14.75% | 66.8 / 102.3 / 78.7 | **FAIL** |
| `strata_exact` (8 leaves) | 1 | 4096 | 17.54 | 21.47 | **+22.45%** | +0.00% | +23.69% | +2.37% | 69.0 / 101.0 / 79.7 | **FAIL** |
| `strata_exact` (8 leaves) | 1 | 16384 | 17.60 | 25.41 | **+44.36%** | +2.58% | +47.28% | +7.09% | 68.2 / 105.0 / 82.1 | **FAIL** |
| `strata_exact` (8 leaves) | 16 | 64 | 11.80 | 14.04 | **+18.99%** | +15.12% | +39.42% | +9.16% | 16.5 / 29.5 / 19.6 | **FAIL** |
| `strata_exact` (8 leaves) | 16 | 512 | 11.92 | 14.08 | **+18.10%** | +14.98% | +22.60% | +7.50% | 16.5 / 30.0 / 19.5 | **FAIL** |
| `strata_exact` (8 leaves) | 16 | 4096 | 11.73 | 14.39 | **+22.70%** | +17.82% | +20.99% | +8.17% | 16.4 / 30.2 / 19.3 | **FAIL** |
| `strata_exact` (8 leaves) | 16 | 16384 | 11.92 | 15.92 | **+33.50%** | +29.82% | +35.45% | +9.38% | 16.5 / 32.0 / 19.7 | **FAIL** |
| `strata_exact` (128 leaves) | 1 | 64 | 52.51 | 55.94 | **+6.52%** | +4.50% | +6.82% | **+0.30%** | 108.6 / 135.8 / 112.7 | **FAIL** |
| `strata_exact` (128 leaves) | 1 | 512 | 52.48 | 56.13 | **+6.95%** | +4.05% | +10.11% | **+0.30%** | 109.2 / 132.1 / 110.3 | **FAIL** |
| `strata_exact` (128 leaves) | 1 | 4096 | 52.48 | 56.13 | **+6.95%** | +4.11% | +9.98% | **+1.22%** | 108.6 / 130.3 / 109.7 | **FAIL** |
| `strata_exact` (128 leaves) | 1 | 16384 | 52.48 | 59.90 | **+14.15%** | +12.08% | +18.15% | **+0.55%** | 108.1 / 133.4 / 111.9 | **FAIL** |
| `strata_exact` (128 leaves) | 16 | 64 | 46.22 | 47.97 | **+3.78%** | +3.67% | +4.54% | **+1.10%** | 52.4 / 65.2 / 55.0 | **FAIL** |
| `strata_exact` (128 leaves) | 16 | 512 | 46.26 | 48.25 | **+4.32%** | +4.22% | +4.86% | **+1.44%** | 50.6 / 63.7 / 53.4 | **FAIL** |
| `strata_exact` (128 leaves) | 16 | 4096 | 46.23 | 48.21 | **+4.30%** | +4.20% | +4.72% | **+1.32%** | 50.6 / 64.0 / 53.3 | **FAIL** |
| `strata_exact` (128 leaves) | 16 | 16384 | 46.23 | 49.15 | **+6.33%** | +6.11% | +7.61% | **+1.48%** | 50.5 / 64.8 / 53.4 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 1 | 64 | 29.95 | 35.71 | **+19.23%** | +2.82% | +26.94% | **-0.32%** | 93.8 / 133.6 / 111.9 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 1 | 512 | 29.95 | 35.90 | **+19.87%** | +7.16% | +27.46% | **+0.96%** | 93.0 / 129.4 / 107.9 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 1 | 4096 | 29.95 | 35.87 | **+19.77%** | +7.51% | +32.55% | **+0.43%** | 94.2 / 131.1 / 105.6 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 1 | 16384 | 29.95 | 37.41 | **+24.89%** | +17.02% | +25.96% | **-1.07%** | 92.3 / 130.2 / 105.0 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 16 | 64 | 24.08 | 27.93 | **+15.99%** | +9.68% | +62.78% | **+2.08%** | 35.6 / 57.8 / 41.6 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 16 | 512 | 24.14 | 30.12 | **+24.78%** | +21.79% | +31.50% | **+1.63%** | 33.7 / 53.2 / 36.6 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 16 | 4096 | 24.02 | 30.04 | **+25.08%** | +24.25% | +39.60% | **+1.92%** | 33.7 / 53.3 / 36.7 | **FAIL** |
| `gemm_fp16_proxy` (`16×4096²`) | 16 | 16384 | 24.02 | 29.89 | **+24.45%** | +23.43% | +26.04% | **+2.37%** | 33.5 / 52.8 / 36.7 | **FAIL** |

## Verdict: **STOP AT GATE A (NO HIDDEN RT BUDGET)**

1. **Zero passing cases:** Even at the smallest ray count (`64` rays) and `batch=16`, OptiX `parallel_rt` fails the `<= 3%` joined / main finish threshold in all 24 configurations (`+3.78%` best-case on 128-leaf attention, `+18.1%..+44.4%` on 8-leaf decode attention, and `+16.0%..+25.1%` behind the Tensor-eligible FP16 GEMM proxy with `+26%..+63%` p90 overhead).
2. **CUDA control beats RT everywhere:** Standalone `cuda_grid` is **3.2× faster** (`3.43 µs` vs `11.10 µs` at `batch=16`), and `parallel_cuda_grid` actually hides inside `<= 2.4%` joined overhead behind both `leaves=128` attention and `gemm_fp16_proxy` — proving the extra latency comes from OptiX launch/scheduling/SM-shader overhead rather than a generic lack of GPU concurrency.
3. **CPU/WDDM wall-time penalty:** Behind `gemm_fp16_proxy (batch=16)`, `parallel_rt` CPU wall time (`52.8–57.8 µs`) is **+58% to +72% higher** than `main` (`33.5–35.6 µs`) and even slower than `serial_rt` (`50.6–55.0 µs`).

Per Decision Gate 4/5 of `README.md`: **stop here** — do not proceed to Vulkan ray-query interop or 3D semantic projection/prefetch.
