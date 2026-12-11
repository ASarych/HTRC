# HTRC KV Leaf Stream — GPU Residency, PCIe UVA Streaming & 4-Format Exact Attention (2026-12-08)

Branch: `experiment/htrc-kv-leaf-stream-20261207`

## Overview

Extends `kv_leaf_plan.hpp` into a complete, CUDA-Graph-capturable GPU streaming stack matching Strata's `kv_mode == 1` (`--kv-resident`) binary page layouts across all four KV formats (`f16`, `i8`, `q4`, `k8v4`):

- **`kv_leaf_plan.hpp`** — Authoritative CPU/device sequential leaf-plan reference and Strata byte-geometry helpers (`page_cells=4`, `leaf_cells=64`, `head_dim=256`, `kv_heads=2`, up to `1,048,576` cells).
- **`kv_leaf_stream_cuda.cuh`** — Header-only CUDA Graph-capturable pipeline:
  1. `kv_leaf_plan_kernel<<<1, 1024>>>`: parallel block-scan GPU planner producing bit-identical `Plan`, strictly ascending representative `ids[0..width-1]`, per-leaf `hot[l]`, and compact `opened_leaves`.
  2. `kv_leaf_resolve_kernel<<<1, 1024>>>` + `kv_leaf_copy_kernel<<<96, 128>>>`: Strata-compatible CLOCK-eviction residency resolver & vectorized 128-bit `uint4` UVA PCIe copier for `f16` (8,192 B/page), `i8` (4,224 B/page), `q4` (2,304 B/page), and `k8v4` (3,264 B/page). Enforces the strict **zero-eviction guard on slot overflow** (`plan.width == 0 && plan.pages > 0`).
  3. `exact_leaf_stream_split<Format>`: dual-plane Split-4 double-buffered exact-leaf attention reading resident pages (`page_table[lp] >= 0`) from VRAM slots and nonresident/overflow pages (`page_table[lp] == -1`) directly from authoritative UVA mapped-host planes using coalesced 128-bit `uint4` raw staging into shared memory.
- **`test_kv_leaf_plan.cpp`** — CPU unit test (`320` page-plan & byte-geometry cases).
- **`bench_kv_leaf_stream.cu`** — RTX 5070 Ti GPU parity, CLOCK eviction bijection, zero-eviction overflow UVA fallback, CUDA Graph capture/replay, and PCIe streaming benchmark suite.

## Build & Run (Windows, CUDA 13.x, MSVC x64 Developer Shell)

```powershell
cl /nologo /O2 /EHsc /std:c++20 test_kv_leaf_plan.cpp /Fe:test_kv_leaf_plan.exe
.\test_kv_leaf_plan.exe
nvcc -O3 -arch=sm_120 -std=c++20 -Xcompiler=/MD bench_kv_leaf_stream.cu -o bench_kv_leaf_stream.exe
.\bench_kv_leaf_stream.exe
```

## Measured RTX 5070 Ti Results

See `RESULTS_RTX5070TI_20261208.md` and `kv-leaf-stream-results.txt`.
