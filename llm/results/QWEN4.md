# Live Qwen4-35B-A3B Integration & Validation — `QSA+` (UVA/DMA) & `HTRC V2` (`htrc-stream-l64-v2`) (2026-12-10)

Executed against real Qwen4-35B-A3B-UD-Q4_K_M weights (`qwen4-trunk40.gguf`, `pack-trunk40`, `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`) on Windows / RTX 5070 Ti (`sm_120`, CUDA 13.2, WDDM Driver `621.40`).

## Exact Overlay Staging & Incremental Build Finding

- **100% Exact SHA-1 Manifest Replay (`graph_qsa_integration.json`):**
  - All 6 target files (`verify.hpp`, `verify.cpp` from `runtime-a741e5c-64k`, `generate.cpp` from `hot-modular-76819f9` + `03-strata-runtime-context.patch`, `strata_gpu_engine.cmake`, `kv_stream.cu`, `attention_modules.hpp`) and all 15 copy headers matched exact LF git blob SHA-1 preimages and postimages.
  - **Windows pitfall observed:** `core.autocrlf=true` converts headers to CRLF on checkout, which causes `install_graph_qsa.py` SHA-1 checks to reject files unless checked out with LF.
- **Critical Incremental Build Requirement Caught Live:**
  - `graph_qsa_integration.json` modifies `htrc_modules::Plan` and `htrc_modules::Request` in `attention_modules.hpp`.
  - Linking only `kv_stream.cu`, `verify.cpp`, and `generate.cpp` against prebuilt `strata_prefill.lib` / `strata_kernels.lib` causes an immediate `0xC0000005` access violation inside prefill due to struct-layout mismatch.
  - Recompiling **`prefill.cpp`** and **`modular_prefill.cu`** (total **5 TUs** + `htrc-stream-l64-v2.dll`) resolved the crash completely without a full rebuild.

## Live Single-PID Streamed INT8 KV Run (`PID=21016`, 8/8 PASS)

- **Profile:** `--serve --kv int8 --max-context 8192 --kv-resident 4096 --prefill 512 --vram-reserve-mib 2800 --expert-cache auto --spec 2 --suffix-draft 0 --lookup-max-t 0 --greedy --deterministic --prompt-cache 0 --conversation-cache-mib 0 --conversation-spill-mib 0`, `STRATA_HC_Q8=0` (resident BF16 HC/indexer projections required by QSA+), `STRATA_DMA_BATCH=1`, `STRATA_PREFILL_WARM=0`.
- **Streamed KV verified:** `KV streaming: 4096 of 8192 cells per QSA layer in VRAM, the K/V in 0.08 GiB of pinned RAM`.
- **Prompt:** Cold 6144-token Russian N73 prompt (`> 4096` resident cells, forcing real cold-page streaming across PCIe), `max_new=96`, 9 required facts.
- **READY capabilities verified:** `attn_prefill_switch attn_modules_v1 attn_qsa_plus_graph_v1 attn_qsa_plus_dma_v1 attn_stream_v2`.

| Case | Attention Option | Prefill (ms) | Decode (ms) | Decode tok/s | Output tok | SHA-256 (12) | Parity | Missing facts | Receipts / Telemetry |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `qsa_start` | `qsa` | 25890.8 | 2992.4 | 28.41 | 85 | `60cd6e7aedb6` | baseline | `[]` | native streamed INT8 |
| `qsa_plus_uva` | `qsa_plus lead=2 pages=128 mib=64` | 10509.5 | 2779.2 | **30.58** | 85 | `60cd6e7aedb6` | **Exact = `qsa`** | `[]` | 10 layers, `transport=uva`, `stage+scratch=6.13 MiB` |
| `qsa_plus_dma` | `qsa_plus transport=dma lead=2 pages=128 mib=64` | 10504.2 | 2921.5 | 29.09 | 85 | `60cd6e7aedb6` | **Exact = `qsa`** | `[]` | 10 layers, `transport=dma`, `layer_calls=850 pages=25633 runs=21469 copies=85876 bytes=108.27 MB batches=1186` |
| `htrc_stream_exact` | `htrc_stream_exact` | 10488.7 | 2942.7 | 28.89 | 85 | `31d0ba19cf4a` | 1-word phrasing diff vs `qsa`, 9/9 facts | `[]` | `ABI=2 L64`, `DMA layers=0`, `forest=26.93 MiB` |
| `htrc_stream_exact_dma` | `htrc_stream_exact transport=dma pages=128 mib=64` | 10457.9 | 2972.9 | 28.59 | 85 | `31d0ba19cf4a` | **Exact = `htrc_stream_exact`** | `[]` | `ABI=2 L64`, `DMA layers=10`, `stage=5.16 MiB`, `forest=26.93 MiB` |
| `htrc_stream_l0125` | `htrc_stream htrc_lambda=0.125` | 10463.5 | 3296.2 | 26.39 | 87 | `2dfb1f160f60` | 9/9 facts | `[]` | `ABI=2 L64`, `DMA layers=0`, `forest=26.93 MiB` |
| `htrc_plus_dma_l0125` | `htrc_plus htrc_lambda=0.125 pages=128 mib=64` | 10456.9 | 3439.9 | 25.29 | 87 | `2dfb1f160f60` | **Exact = `htrc_stream_l0125`** | `[]` | `ABI=2 L64`, `DMA layers=10`, `stage=5.16 MiB`, `forest=26.93 MiB` |
| `qsa_return` | `qsa` | 10448.7 | 2782.6 | 30.55 | 85 | `60cd6e7aedb6` | **Exact = `qsa_start`** | `[]` | native return, same PID `21016` |

## Key Takeaways & Remaining Unverified Scope

- **DMA correctness proven end-to-end on real Qwen4:** All three DMA pairs (`qsa_plus_dma == qsa_plus_uva == qsa`, `htrc_stream_exact_dma == htrc_stream_exact`, `htrc_plus_dma_l0125 == htrc_stream_l0125`) produced **100% bit-for-bit identical token sequences** while moving `108.27 MB` (`25,633` pages) through the copy-engine DMA stage.

## Live Fast-Profile Speed Benchmark (`ranked.bin`, NO `--deterministic`, 8K & 32K Streamed INT8 KV)

Follow-up run in Codex's real `80–95 tok/s` profile (`--expert-profile ranked.bin --expert-cache 3600`, **NO `--deterministic`**, adaptive overlap ON, `STRATA_HC_Q8=0`, `--max-context 32768 --kv int8 --kv-resident 4096` -> 87.5% cold KV in RAM at `32000` tokens, single PID, `0` missing facts across all 16 cases):

| Mode | 8K (`7936` tok) | 32K (`32000` tok, 87.5% RAM) | 32K ms/tok | Delta vs warmed native `32k_qsa_2` |
| --- | ---: | ---: | ---: | --- |
| `qsa` (native streamed INT8, warmed) | **83.72 / 82.02 tok/s** | **83.99 tok/s** *(first cold: 56.82)* | **11.91 ms** | **baseline (1.00×)** |
| `qsa_plus_uva` (`lead=2 pages=128`) | 82.95 tok/s | 82.21 tok/s | 12.16 ms | **−2.1%** (parity, no speedup) |
| `qsa_plus_dma` (`transport=dma`, default unbatched) | 55.05 tok/s | 47.19 tok/s | 21.19 ms | **−43.8%** (`307,832` individual `cudaMemcpyAsync` calls = 2,199/tok + per-token `cudaStreamSynchronize`) |
| `htrc_stream_exact` (`ABI=2 L64 λ=0`) | 62.78 tok/s | 51.70 tok/s | 19.34 ms | **−38.4%** (multi-kernel launch + PDL off) |
| `htrc_stream_exact_dma` (`ABI=2 L64 λ=0 + DMA`) | — | 56.14 tok/s | 17.81 ms | **−33.2%** |
| `htrc_stream` (`ABI=2 L64 λ=0.125`) | 57.00 tok/s | 23.81 tok/s | 41.99 ms | **−71.7%** (cold-RAM summary build + extra far-leaf UVA reads) |
| `htrc_plus` (`ABI=2 L64 λ=0.125 + DMA`) | 37.37 tok/s | 20.87 tok/s | 47.92 ms | **−75.2%** |

### Honest Speed Verdict
- **None of the new kernels (`QSA+` UVA/DMA, `HTRC V2` exact / `λ=0.125` / `htrc_plus`) accelerate Qwen4-35B-A3B over native streamed INT8 QSA at 8K–32K in the `83 tok/s` profile:**
  1. Native QSA already attends only to Top-2048 cells (`<= 512` pages), which stays almost entirely resident in the 1024-slot VRAM CLOCK cache even at 32K (`83.99 tok/s`, unchanged from 8K `83.72 tok/s`).
  2. Default unbatched DMA submits thousands of tiny `cudaMemcpyAsync` calls per token (`307,832` over 140 tokens) plus a per-token `cudaStreamSynchronize(cs_)` on Windows WDDM, causing a severe regression (`83.99 -> 47.19 tok/s`).
  3. `HTRC V2` with `λ > 0` builds summaries across the cold 32K host prefix and reads additional far leaves that native QSA never touches, trading decode speed (`83.99 -> 23.81 tok/s`) for far-tail approximation rather than speeding up Top-2048.
- **Still unverified:** `f16/q4/k8v4` live runs, real NVMe Windows BypassIO (no NVMe drive on this host), speculative decoding, and Bonsai (`PTQ1_0`) end-to-end inference.
