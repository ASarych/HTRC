# Live RTX 5070 Ti Validation: Inkling-2-Mini HTRC Block-Sparse Global Attention (2026-12-10)

## 1. Environment & Target Model

- **GPU:** NVIDIA GeForce RTX 5070 Ti (16 GiB GDDR7, `sm_120` / `sm_120a`), CUDA 13.2, Windows 11.
- **Engine:** Standalone `strata-inkling` (`0.1.74`) built from `Strata/engine/src/inkling2` (`sm_120`/`sm_120a`) + HTRC overlay ([ink_htrc.cuh](../inkling2-mini/ink_htrc.cuh), [ink_runner_htrc.patch](../inkling2-mini/ink_runner_htrc.patch)).
- **Model:** `Inkling-2-Mini-Q4_K_M.gguf` (`18.66 GB`, `inkling2_loop`, 24 physical layers → 48 virtual visits via 3× loop over layers 6..17, 128 experts / top-8 = 3,072 total experts, `24 Q / 8 KV / D=128`, **zero RoPE**, `rel_extent = 1024`, 40 SWA-1024 visits + **8 dense global full-attention visits** at physical layers `5, 11, 17, 23`).
- **Benchmark harness:** [run_inkling_suite.py](../inkling2-mini/run_inkling_suite.py) — Russian technical haystack with 9 distinct facts spread uniformly across 5%..95% of prompt (`temperature=0`, `ckpt=0`, `Thinking effort level: 0`).

## 2. Why Inkling-2-Mini Is Structurally Ideal for HTRC

Unlike Qwen4-35B-A3B (which already ships native QSA Top-2048 sparse attention), Inkling-2-Mini's 8 global visits are **100% dense full attention** (`16 KiB/token` in FP8 KV across all 8 visits):
1. **Zero RoPE** → keys do not rotate with position.
2. **Relative bias is identically `0.0f` beyond distance `1024`** (`rel_proj_pad[:, 1024] == 0.0f`).
3. Therefore, keeping an unconditional recent window of `1024` tokens + initial sink window (`128` tokens) means that for every middle token, a per-page FP16 `(k_min, k_max)` bounding box in VRAM yields an **exact mathematical upper bound** on `max_{t in page} (q · k_t)` with zero RoPE distortion and zero relative-bias error:
   - `page=64`: `32 KiB/page` across 8 visits = **3.125%** of FP8 KV (`32 MiB` @ 64K, `64 MiB` @ 128K).
   - `page=32`: `64 KiB/page` across 8 visits = **6.25%** of FP8 KV (`64 MiB` @ 64K, `128 MiB` @ 128K).
4. **Max-normalized GQA group pooling** (`score(page) = max_{r in 0..2}(UB_r(page) - max_{p'} UB_r(p'))`) prevents any high-norm Q head from starving its 2 sibling Q heads sharing the same KV head, while reading each selected Host-KV page only once for all 3 Q heads.
5. **100% CUDA-Graph safe:** reads `qp = d_pos[0]` on device with fixed launch grids; reuses stock `k_ink_flash_gqa_merge`.

## 3. Live Benchmark Matrix (RTX 5070 Ti, FP8 KV, `STRATA_INK_GGUF_COMPACT=1`, `STRATA_INK_TIER=0`)

Common settings: `STRATA_INK_GGUF_COMPACT=1` shrinks trunk from `3.29 GB` → `1.26 GB` (+2 GiB VRAM freed for experts/KV), `STRATA_INK_TIER=0` keeps only overflow experts in pinned host RAM (`4.86 GB` for 881 host experts vs `16.82 GB` shadow arena), `--chunk 256 --kv fp8`.

| Run / Profile | GPU / Host Experts | Global KV Placement | HTRC / Tail-Skip | Short Q&A (43 tok) | 4K (4,198 tok) | 16K (16,487 tok) | 32K (32,840 tok) | 64K (64,114 tok) | 128K (128,100 tok) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline non-compact** (`--bench`, `TIER=0`, `max_ctx=8192`) | `1832 / 1240` | `0 VRAM + 8K Host` | off | — | `20.4 tok/s`<br>pf `186.4` | — | — | — | — |
| **A: Dense Host-KV** (`compact_64k`) | `2191 / 881` | `0 VRAM + 64K Host` | off | `37.86 tok/s`<br>(OK) | `28.91 tok/s`<br>pf `199.3`, **9/9** | `15.19 tok/s`<br>pf `197.6`, **9/9** | `10.00 tok/s`<br>pf `191.3`, **9/9** | `6.32 tok/s`<br>pf `167.5`, **9/9** | `~3.4 tok/s` *(extrap.)* |
| **B: Dense VRAM-KV + `TC_ATTN=1`** (`vram_kv_64k`, `--vram-experts-gb 9.5 --kv-offload off`) | `1878 / 1194` | `64K VRAM + 0 Host` (VMM) | `TC_ATTN=1` | `30.44 tok/s`<br>(OK) | `34.27 tok/s`<br>pf `175.7`, **9/9** | — | `34.16 tok/s`<br>pf `174.9`, **9/9** | `33.44 tok/s`<br>pf `171.4`, **9/9** | *needs `2.1 GiB` VRAM (−400 experts)* |
| **C: HTRC v1 Host-KV** (`htrc_host_kv_128k`, `page=64, mid=2048`) | `2191 / 881` | `3.5K VRAM + 127.5K Host` (`64.2 MiB` VRAM bounds) | `HTRC=1`, `P=64, B=2048` | `37.02 tok/s`<br>(OK) | `33.50 tok/s`<br>pf `204.7`, **9/9** | — | `31.26 tok/s`<br>pf `196.4`, **9/9** (`3.13×` vs A) | `31.04 tok/s`<br>pf `183.4`, **1/9*** (`4.91×` vs A) | `30.44 tok/s`<br>pf `168.4`, **7/9**** (`~9×` vs A) |
| **D: HTRC v1 Tuned + `turbo-max`** (`htrc_p32_b4096_tmax_128k`, `page=32, mid=4096`) | `2191 / 881` | `5.4K VRAM + 125.7K Host` (`128.4 MiB` VRAM bounds) | `HTRC=1`, `P=32, B=4096`, `turbo-max` | **`45.73 tok/s`**<br>(OK) | — | — | — | **`32.70 tok/s`**<br>pf `198.3`, **9/9** (**`5.17×`** vs A) | **`31.94 tok/s`**<br>pf `179.4`, **9/9** (**`~9.4×`** vs A) |

\* At 64K with coarse `page=64, mid=2048` (3.2% context), the model extracted Fact #1 (`ОНИКС-952`) verbatim and entered a self-verification loop.
\*\* At 128K with `page=64, mid=2048` (1.6% context), the model extracted Facts #1..#7 verbatim in order and hit `max_new=140` due to ~30 tokens of hesitation on Fact #1.
**Tightening to `page=32, mid=4096` (Run D) eliminated all hesitation and achieved clean, zero-loop `9/9` recall on BOTH 64K (`120` gen tokens) and 128K (`124` gen tokens) at `32.70` and `31.94 tok/s`.**

## 4. VRAM Trade-Off Verdict: Experts vs KV Cache (RTX 5070 Ti 16 GiB)

Measured marginal latency cost of spilling **1 GiB** from VRAM to Host RAM:
- **Spilling 1 GiB of outer-layer experts to RAM:** **`+2.5 ms/token`** (`313` experts ≈ `1.76 GiB` moved between Runs A and B cost only `~3–5 ms/tok`).
- **Spilling 1 GiB of dense FP8 KV to RAM (without HTRC):** **`+132 ms/token`** (`+2.05 ms` per 1K tokens over PCIe UVA: `33.4 → 6.32 tok/s` at 64K).

### Practical Allocation Rule
1. **Without HTRC (dense attention):** KV cache in VRAM is **~50× more valuable per GiB** than outer-layer experts. Up to 64K–128K, always prioritize VRAM for KV (`--kv-offload off --vram-experts-gb 9.5`) before filling remaining VRAM with experts.
2. **With HTRC (`STRATA_INK_HTRC=1, PAGE=32, BUDGET=4096`):** Host-KV streaming collapses from `+132 ms/GiB` to a **constant `~5–8 ms/tok` independent of context length** (`64K: 32.70 tok/s` → `128K: 31.94 tok/s`, only `+0.7 ms` for `+64K` tokens).
   - **Up to 64K:** Dense VRAM-KV (`33.44 tok/s`) and HTRC Host-KV (`32.70 tok/s`) tie in speed and accuracy (`9/9`).
   - **128K–1M:** Keep **maximum hot experts in VRAM** (`2191` GPU experts) and keep the multi-gigabyte KV cache in Host RAM behind HTRC (`128 MiB` VRAM bounds at 128K) — the measured 128K result is **31.94 tok/s** with **9/9** needle recall. Larger contexts are proposed, not measured; dense Host-KV at 128K is an extrapolation.

## 5. Runtime Knobs Added by `ink_htrc.cuh`

- `STRATA_INK_HTRC=1` — enable HTRC block-sparse decode attention on the 8 global visits (`mode==0, M==1`, single-slot, CUDA-Graph safe).
- `STRATA_INK_HTRC_PAGE=32` (default `64`, range `16..256`) — tokens per `(k_min, k_max)` bounding-box page.
- `STRATA_INK_HTRC_BUDGET=4096` (default `2048`) — middle tokens selected via max-normalized GQA group upper bound.
- `STRATA_INK_HTRC_SINK=128` (default `128`) — unconditional initial sink tokens.
- `STRATA_INK_HTRC_RECENT=1024` (default `1024`) — unconditional recent exact window (covers full `rel_extent=1024`).
- `STRATA_INK_HTRC_ONLY_HOST=1` (default `0`) — apply HTRC only when `kv.host_cap > 0`.
