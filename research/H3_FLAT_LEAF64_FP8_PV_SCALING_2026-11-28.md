# HTRC Flat: `LEAF=32/64`, fused 2-pass `FP8 PV`, and `group=1/2/4` scaling vs Dense INT8 & Sol

Date: 2026-11-28. Branch: `experiment/flat-memory-to-speed-balanced-20261113`.
Base HEAD: `846543005d53f1075a320b111e4047b8cc7b1cca`.
Opt-in implementation: `h3/htrc_flat_fp8_leaf.py`, `tools/benchmark_h3_flat_fp8_leaf_scaling.py`,
`tools/test_h3_flat_fp8_leaf_cpu.py`.

> **Scope:** Standalone opt-in research kernels and verified RTX 5070 Ti (SM120) measurements
> against `comfy_kitchen.int8_attention` (Dense INT8) and `comfy_kitchen.sol_attn` (`tau=0` / `tau=1`).
> Production defaults (`h3/htrc_flat_triton.py`, `h3/htrc_flat_directflow_live.py`, `main`) are unchanged.
> Quality oracle is exact FP32 dense attention (TF32 disabled) on real MiniMax-H3 full-Q captures,
> not bit-exact parity with legacy `LEAF=16/BF16-PV` Flat.

## Motivation

Prior 2026-11-16 profiling of the pinned `LEAF=16, group=1, splits=4, BF16 PV` Graph baseline showed
`_tile_kernel` (62.74%) and `_stats_kernel` (22.83%) accounted for 85.6% of GPU activity, with
`_tile_kernel` pinned at 255 registers / 49,664 B SMEM (2 CTA/SM). Incremental bit-exact tweaks
(`RB=2+Late-Q`, `stages=1`, `split_stream VB`, `fused_vb`, near `K8` repacking, `group=14/28`)
all closed `NO_GO`.

Relaxing bit-exactness to the canonical dense-FP32 relative-L2 oracle unlocks five structural changes:
1. **Fused 2-pass Triton `V_f8` quantization** (`V`-smoothing + per-channel `float8_e4m3fn`), using
   the exact identity $\max_t |v_t - \bar{v}| = \max(\max_t v_t - \bar{v}, \bar{v} - \min_t v_t)$
   to compute `v_mean` and `sv` in a single read of `V`, followed by a single write of `V_f8`.
2. **Zero-in-loop-dequant `FP8 (e4m3)` PV** (`(p * 448.0).to(tl.float8e4nv)` against `V_f8` / `VB_f8`),
   rescaling once by `sv / 448.0` and adding `v_mean` in the epilogue. Cuts Tile SMEM from 49,664 B
   to 37,376 B and leverages SM120 FP8 Tensor Cores.
3. **`BF16` Tensor Core `_stats_bf16_log2_kernel`** + `exp2/log2` across stats/rowmax/tile + hoisted
   `sdq * log2(e)` and `sq * scale * log2(e)` + removal of dead `qb`/`dqb` under `I8=1`.
4. **`splits=1` direct output epilogue** (`DIRECT_OUT=1`, no `PM/PL/PACC` buffers or merge launch
   when `win_tiles >= 32` saturates 70 SMs across 8 heads).
5. **Coarser leaves (`LEAF=32` / `LEAF=64 == BN_NEAR`) + per-leaf INT8 `K` scale + center sharing (`group=2/4`)**:
   at `LEAF=64`, each near iteration performs one scalar `IDX` load and reads a contiguous 64-token block,
   while `nb` and `G/VB/LZ` memory shrink 4x.

## Verified RTX 5070 Ti Measurements (`torch 2.12.1+cu130`, `triton 3.6.0`)

Hardware: NVIDIA GeForce RTX 5070 Ti (SM120, 16 GiB).
Timing protocol: 5 untimed warmups + 7 CUDA Event timed calls (`H=8` heads = 1 head group = 1/7 of
a 56-head H3 block). Inputs: real full-Q MiniMax-H3 capture `20260926-201504/attention_block_00_call_01.pt`
(40,759 tokens, 4 real heads tiled to 8 heads; sliced/tiled to `18,688`, `40,704`, and `81,920` tokens
aligned to 64 so every backend attends the exact same key set).

### Fused 2-pass `V_f8` quantizer accuracy and latency
- Parity vs PyTorch FP32 reference (`8 × 40,704 × 128`): `vmean_max_abs_diff = 3.73e-9`,
  `sv_max_abs_diff = 0.0`, `vf8_deq_rel_l2 = 1.40e-5 %`.
- GPU latency (`H=8`): **0.11 ms** (`18.7k`), **0.28 ms** (`40.7k`), **0.56 ms** (`81.9k`) — ~10x
  faster than unfused PyTorch ops (1.22 / 2.84 / ~5.5 ms).

### Speed and `block_00` FP32-dense quality across sequence lengths (`H=8`, median ms)

| Method | `N=18,688` ms (spread / L2) | `N=40,704` ms (spread / L2) | `N=81,920` ms (spread) | Est. 56h @ 82k |
|---|---:|---:|---:|---:|
| `ck_int8_dense` (`comfy_kitchen`) | **5.35** (10.1% / 0.39%) | **25.45** (4.6% / 0.40%) | **105.26** (1.5%) | 736.8 ms |
| `ck_sol_tau0` (`comfy_kitchen`) | **4.15** (13.5% / 4.85%) | **17.07** (1.9% / 2.51%) | **68.50** (0.5%) | 479.5 ms |
| `ck_sol_tau1` (`comfy_kitchen`) | **2.43** (11.7% / 8.56%) | **9.02** (2.9% / 6.19%) | **34.89** (1.4%) | 244.3 ms |
| `orig_leaf16_bal512_s4_g1` (baseline) | 12.73 (4.6% / 2.77%) | 41.80 (2.1% / 3.32%) | 147.58 (0.7%) | 1033.0 ms |
| `leaf16_bal512_fp8pv_s1_g4` | 8.80 (3.2% / 3.58%) | 24.52 (3.8% / 3.78%) | 71.19 (1.3%) | 498.3 ms |
| `leaf32_8k_fp8pv_s1_g1` | 9.07 (5.6% / 3.89%) | 25.03 (1.9% / 3.97%) | 72.36 (0.7%) | 506.5 ms |
| `leaf32_8k_fp8pv_s1_g2` | 7.58 (3.1% / 4.43%) | 24.44 (13.4% / 5.19%) | 52.37 (1.8%) | 366.6 ms |
| `leaf32_8k_fp8pv_s1_g4` | 7.40 (4.4% / 4.82%) | **18.99** (2.3% / 5.66%) | **48.70** (1.0%) | 340.9 ms |
| **`leaf64_8k_fp8pv_s1_g1`** | **7.40** (3.7% / 4.85%) | **19.67** (1.9% / 5.89%) | **55.64** (1.7%) | **389.5 ms** |
| **`leaf64_8k_fp8pv_s1_g2`** | 7.16 (8.3% / 5.86%) | **19.58** (1.4% / 5.95%) | **41.46** (2.1%) | **290.2 ms** |
| `leaf64_4k_fp8pv_s1_g1` | 5.07 (3.9% / 8.31%) | 14.51 (1.9% / 6.68%) | 45.38 (1.5%) | 317.7 ms |
| `leaf64_4k_fp8pv_s1_g2` | 4.10 (6.8% / 18.14%) | 11.01 (2.9% / 7.00%) | 30.82 (1.7%) | 215.8 ms |

Stage breakdown at `N=81,920` (`H=8`, ms):
- `orig_leaf16_bal512_s4_g1`: `quant_k=0.29`, `stats=64.06`, `rowmax=12.90`, `topk_excl=14.94`, `tile=54.02`, `merge=2.09`
- `leaf64_8k_fp8pv_s1_g1`: `quant_k=0.29`, `quant_v=0.56`, `stats=22.22`, `rowmax=2.83`, `topk_excl=1.88`, `tile=26.06`, `merge=0.0`
- `leaf64_8k_fp8pv_s1_g2`: `quant_k=0.30`, `quant_v=0.56`, `stats=11.43`, `rowmax=1.91`, `topk_excl=0.96`, `tile=25.25`, `merge=0.0`

### Multi-block real-H3 quality check (`N=40,704`, 4 real heads, exact FP32 dense oracle)

| Method | `block_00` relL2 (maxH) | `block_24` relL2 (maxH) | `block_49` relL2 (maxH) |
|---|---:|---:|---:|
| `ck_int8_dense` | 0.40% (0.57%) | 0.78% (0.84%) | 1.46% (1.93%) |
| `ck_sol_tau0` | 2.51% (3.15%) | 6.70% (8.98%) | 3.46% (6.97%) |
| `ck_sol_tau1` | 6.19% (8.72%) | 17.36% (24.25%) | 8.24% (16.52%) |
| `orig_leaf16_bal512_s4_g1` | 3.32% (4.57%) | 23.62% (40.45%) | 7.69% (18.16%) |
| `leaf16_bal512_fp8pv_s1_g4` | 3.78% (4.97%) | 26.45% (43.00%) | 16.24% (20.91%) |
| **`leaf32_8k_fp8pv_s1_g1`** | **3.97% (5.68%)** | **20.21% (31.92%)** | **7.21% (15.45%)** |
| `leaf32_8k_fp8pv_s1_g2` | 5.19% (7.98%) | 22.23% (32.22%) | 9.90% (19.81%) |
| `leaf32_8k_fp8pv_s1_g4` | 5.66% (8.18%) | 24.37% (33.46%) | 16.62% (21.13%) |
| **`leaf64_8k_fp8pv_s1_g1`** | **5.89% (8.69%)** | **22.45% (32.99%)** | **7.25% (15.26%)** |
| `leaf64_8k_fp8pv_s1_g2` | 5.95% (8.66%) | 23.55% (33.71%) | 11.90% (20.15%) |
| `leaf64_4k_fp8pv_s1_g1` | 6.68% (9.85%) | 32.66% (46.02%) | 20.98% (27.34%) |

## Key Findings and Negative Results

1. **Micro-optimizations alone inside `LEAF=16, group=1` (`exp2`, `BF16` stats, `splits=2`) yield only ~2–3%** (41.8 -> ~40.4 ms at 40k; 147.6 -> 142.7 ms at 82k). Tile registers remain capped at 255 (2 CTA/SM).
2. **`LEAF=32/64` + `FP8 PV` + `splits=1` delivers 2.1–2.65x speedup over baseline HTRC Flat and overtakes both Dense INT8 and `Sol tau=0` at long context:**
   - At `40,704` tokens, `leaf64_8k_fp8pv_s1_g1` (19.67 ms) is **2.13x faster than baseline HTRC** and **23% faster than `ck_int8_dense`** (25.45 ms).
   - At `81,920` tokens, `leaf64_8k_fp8pv_s1_g1` (55.64 ms) is **2.65x faster than baseline HTRC**, **47% faster than `ck_int8_dense`** (105.26 ms), and **19% faster than `ck_sol_tau0`** (68.50 ms); `leaf64_8k_fp8pv_s1_g2` reaches **41.46 ms** (3.56x faster than baseline, 39% faster than `ck_sol_tau0`).
3. **Quality surprise on deeper blocks (`block_24` and `block_49`):** `leaf32_8k_fp8pv_s1_g1` and `leaf64_8k_fp8pv_s1_g1` are **more accurate than legacy `orig_leaf16_bal512`** on both `block_24` (20.21% / 22.45% vs 23.62%) and `block_49` (7.21% / 7.25% vs 7.69%).
4. **Warning on `group=4` (and `LEAF=64 + group=4`):** Sharing one center across 256 sequential queries (`group=4`) degrades `block_49` from ~7.2% to ~16.2–16.6% L2, and combining `LEAF=64 + group=4` causes severe far-logit overshoot on head 1 (up to 69.9% per-head L2 / 39.0% global on `block_00`). Do **not** use `LEAF=64 + group=4` on sequential query order without semantic clustering or far-logit clamping.
5. **Honest comparison vs `Sol`:** On short contexts (`18,688` tokens), native C++/CUTLASS `ck_int8_dense` (5.35 ms) and `ck_sol_tau0` (4.15 ms) remain faster than HTRC Flat (`7.40 ms` at `leaf64_8k_g1`). Furthermore, on `block_24` at 40k, `ck_sol_tau0` achieves 6.70% L2 vs 20.2–23.6% for fixed-8k-key HTRC Flat because `tau=0` dynamically routes roughly half of all key blocks (~20k keys) exactly. HTRC Flat's genuine niche is long context (`>= 40k–82k+`) under tight 16 GiB VRAM budgets using `leaf64_8k_fp8pv_s1_g1` (or `leaf32_8k_fp8pv_s1_g1` / `leaf64_8k_fp8pv_s1_g2`).
6. **Still UNRUN:** Full 56-head CUDA Graph integration into `htrc_flat_directflow_live.py`
   and 5 s Full HD (~82k tokens) real-video run.

## 2026-11-28 Addendum — Exact trailing tail (`N % leaf != 0`) and real 124-frame HyperFlow video A/B

Added zero-copy exact trailing-key fusion (`1..leaf-1` tokens, `HAS_TAIL=1`) inside `_tile_fp8_leaf_kernel`
and opt-in live H3 dispatch (`APL_HTRC_FLAT_DISPATCH=fp8_leaf`) in `h3/htrc_flat_live_backend.py`
via zero-copy BHSD head-group slicing (`H_group=8`), keeping `"eager"` and `"graph"` unchanged.

### Unaligned full-capture accuracy (`attention_block_00_call_01.pt`, `ck.int8_attention` reference)
- `N = 40,759` (`ntail = 55`): full-N relL2 **8.50%**, last-64 tail rows relL2 **2.545%**, all finite.
- `N = 18,723` (`ntail = 35`): full-N relL2 **10.246%**, all finite.

### Real 124-frame (40,759-token) HyperFlow 14B NVFP4 video comparison (RTX 5070 Ti 16 GiB)

Common setup: `minimax_h3_ref2va_hyperflow_flash_14b-nvfp4_from_int8.safetensors`,
encoder `p-h3-image_text_encoder_w4a8.safetensors`, prompt `bear_fight_reference.txt`,
reference `APL_klein_quality_anime_safe20_seed20260911_00001_.png`, `1344x768`, **124 frames**
(**40,759 tokens**, 56 heads, 49 blocks), 6 Euler steps, CFG 1, seed `424242`.
All three 6-step denoised latents (`(1, 24, 37, 48, 84)`, all finite) were decoded identically
with `-VideoDecoder causal` to `1344x768`, 24 fps, 5.17 s `.mp4`. One run per configuration.

| Attention backend | Step 1 (cold) | Steps 2–6 (approx. s) | Steps 2–6 sum | VRAM notes | Latent vs Dense (`relL2` / `cos`) | MP4 vs Dense (`PSNR` / `SSIM`) |
|---|---:|---|---:|---|---|---|
| `comfy_kitchen_int8` (Dense INT8) | 43.4 s | 15 / 15 / 15 / 16 / 15 | **~76 s** (15.2 s/step) | 3 contractions, 0 denials | Reference | Reference |
| `sol_kitchen_chunked` (`tau=0.0`) | 42.3 s | 11 / 12 / 12 / 13 / 12 | **~60 s** (12.0 s/step) | 0 contractions, 0 denials | 40.85% / 0.9173 | **21.19 dB** / **0.7466** |
| **`htrc_flat_fp8_leaf` (`LEAF=64, 8k, FP8-PV, g=1, s=1`, eager)** | 68.2 s | 16 / 16 / 17 / 16 / 17 | **~82 s** (16.4 s/step) | **0.78 GiB peak drop**, 8.67 GiB free, 0 contractions/denials | 45.31% / 0.8976 | **20.64 dB** / **0.7202** |

Notes:
- Previous fastest documented 124-frame HTRC Flat run (`README.md`, 2026-10-02, `fast` 256 leaves)
  was **24.4–25.0 s/step**. Eager `htrc_flat_fp8_leaf` (`balanced` 8k exact keys, no CUDA Graph)
  reaches **16–17 s/step** (~1.5x faster end-to-end denoise step than prior HTRC Flat, within
  ~1.2 s/step of C++/CUTLASS `comfy_kitchen_int8`, and ~4.4 s/step behind `sol_kitchen_chunked tau=0`).
- Visual frame inspection (`t=2.0 s`) confirmed clean 2D anime rendering, preserved character
  identity/wardrobe/armor/composition, and no corruption or color drift.
- Cross-comparison `fp8leaf64_g1` vs `sol_tau0`: PSNR `20.29 dB`, SSIM `0.7154`.
- Host RAM note: during the initial TRT VAE decode after denoising, host lifecycle admission denied
  TRT VAE decode (`physical=5.38 GiB required=8.45 GiB`) after saving the latent; decoding all three
  saved latents via `-FromLatent -VideoDecoder causal` succeeded cleanly (~31 s per 124-frame clip).

