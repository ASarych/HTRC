# HTRC: Routed Exact Blocks and Local Softmax Statistics for Long-Context Inference on Consumer GPUs

**Research note — 11 December 2026 — Research Preview, not peer reviewed**

## Abstract

Long-context inference is constrained by attention computation and movement of keys and values between GPU memory and host RAM. Hierarchical Tilted Routed Collapse (HTRC) is a family of research methods that route selected blocks to direct evaluation and, in the original hierarchical and video variants, approximate the remaining contribution with local softmax statistics. The video and causal implementations are distinct. On an RTX 5070 Ti (16 GiB), Flat FP8 Leaf reduced denoising time from 124.6 to 113.3 s and runtime memory reserve from 6.22 to 2.80 GiB in a paired 124-frame FastH3 Trim experiment. A separate 260-frame Flat run completed where native VSA failed memory admission. On Ternary-Bonsai-2.5-27B, HTRC v5 increased decode throughput from 23.89 to 74.04 tok/s (3.10×) on a 244,988-token non-redistributed corpus, with 10/11 questions and 24/25 automatic answer groups in both configurations. Inkling-2-Mini with SF4 repack and host KV achieved 39.88 tok/s at 64K, while an earlier profile sustained 31.94 tok/s at 128K; both passed nine-fact retrieval fixtures. Native Qwen4 sparse attention remains faster in the measured 8K–32K profile. We release mathematical references, selected kernels, harnesses and recorded positive and negative results. Equal quality, universal acceleration and independent reproduction are not established.

## 1. Motivation and scope

Exact IO-aware attention reduces memory traffic without dropping tokens. At long sequences, arithmetic and memory transfers can still dominate. In a video DiT, Q/K/V are recomputed as the latent changes; autoregressive inference instead retains a growing KV cache, with potentially expensive PCIe traffic when it exceeds GPU memory.

We investigate (i) hierarchical local softmax expansions, (ii) tree-free Flat leaf summaries with direct correction, and (iii) model-specific sparse selection and KV residency for causal decode. These are not interchangeable implementations of one formula. The shared objective is to concentrate individual-key work and memory traffic where useful, with explicit approximation or native fallback semantics.

## 2. Mathematical reference

For a finite block B, set s=q/sqrt(d), Z_B(s)=sum_j exp(s·k_j), L_B(s)=log Z_B(s), and u_B(s)=sum_j p_j(s)v_j, with p_j=exp(s·k_j)/Z_B(s). Sums are over B. Direct differentiation gives

$$
\nabla L_B=\mathbb{E}[K],\quad
\nabla^2 L_B=\operatorname{Cov}(K,K),\quad
D u_B=\operatorname{Cov}(V,K).
$$

For children i evaluated at the same center s0, with weights w_i=exp(L_i-L_B), parent statistics obey

$$
L_B=\operatorname{logsumexp}_i L_i,\quad
g_B=\sum_i w_i g_i,\quad u_B=\sum_i w_i u_i,
$$

$$
H_B=\sum_i w_i[H_i+(g_i-g_B)(g_i-g_B)^T],
$$

$$
J_B=\sum_i w_i[J_i+(u_i-u_B)(g_i-g_B)^T].
$$

These finite-mixture derivative identities are exact, not a novelty or complexity claim. For displacement delta from the center, approximate log mass by L_B + g_B·delta + 1/2 delta^T H_B delta and conditional value by u_B + J_B delta. A mass-weighted opening heuristic chooses whether to traverse or approximate a node. It is not a certified global output-error bound.

For a disjoint block cover, a stable merge is

$$
o(q)=\frac{\sum_B e^{L_B-M}u_B}{\sum_B e^{L_B-M}},\qquad M=\max_B L_B.
$$

Evaluating all terms exactly recovers dense attention up to numerical arithmetic. A block routed to direct evaluation must be excluded from approximate contributions to avoid double counting. Truncated expansions and numerical quantization introduce distinct errors.

See [theory](theory/), [proof status](theory/PROOF_STATUS.md), and [CPU reference](../src/htrc_reference/). The original hierarchical prototype reduced an offline source-work proxy 18.99×, but an early 243-frame run required about 170 s for one block, not a full denoising step. That proxy is not a GPU speedup.

## 3. Flat HTRC for video

Flat removes recursive traversal. Group queries near centers, partition K/V into leaves, compute leaf statistics at centers, approximate far contributions, and evaluate selected near leaves directly. The original Flat operator uses local log-mass linearization (optional isotropic curvature) and constant far values. The newer FP8 Leaf path uses 64-token leaves, INT8 Q/K, FP8 value products, fused statistics, normalized softmax-mass routing, 3D grouping and direct output. “Exact keys” means individually evaluated rather than collapsed into statistics; it does not imply FP32 arithmetic or bitwise dense parity.

For the tested VSA-trained FastH3 Trim checkpoint, the eight-step inference policy runs dense INT8 at sampler steps 0 and 1, then Flat from step 2. Starting sparse at step 0 caused duplicated characters in the same scene. The 4×4×4 space-time grouping requires valid token layout. The host must budget dense warmup separately. This is inference-time adaptation, not retraining.

Code: [FP8 Leaf](../h3/htrc_flat_fp8_leaf.py), [step-aware API](../h3/inference.py), [operator semantics](theory/FLAT_HTRC_OPERATOR.md). The public operator is not a complete model loader or video generator.

### 3.1 Recorded model-level measurements

RTX 5070 Ti 16 GiB, torch 2.12.1+cu130, Triton 3.6.0, original H3 runtime. FastVideo FastH3 Trim NVFP4, I2V, 1344×768, 124 frames, 40,756 tokens, 56 heads, 42 blocks, eight res_multistep steps, seed 424242. Both arms use two initial dense INT8 steps.

| Attention | Denoise (s) | Steps 4–8 (s/step) | Runtime reserve (GiB) | Forced contractions |
|---|---:|---:|---:|---:|
| Native VSA, keep 10% | 124.6 | 9.29 | 6.22 | 5 |
| Flat FP8 Leaf, 3D | 113.3 | 8.62 | 2.80 | 0 |

Denoise time falls 9.1% (1.10× ratio); runtime reserve falls 55%, not total VRAM consumption. Denoise excludes other pipeline stages. PSNR/SSIM versus VSA were 16.32 dB/0.4862; visual inspection reported similar scene/choreography and no duplicated characters. Neither output equality nor perceptual equivalence is established.

A separate 260-frame, 1344×768, 78,898-token, eight-step Flat run completed in 290 s; warm steps averaged 26.6 s. Native VSA failed block-0 memory admission (12.54 GiB required, 11.61 GiB free). This is workload feasibility under recorded memory policy, not a matched 260-frame comparison with two dense warmup steps or a universal capacity limit.

For a separate 124-frame HyperFlow 14B NVFP4 run (six Euler steps, 49 blocks), warm steps 2–6 totaled about 76 s for Dense INT8, 60 s for Sol tau=0, 63 s for Flat FP8 Leaf v3. Flat did not beat Sol on the warm-step sum.

### 3.2 Operator scaling and accuracy

At 81,920 tokens, single-block attention measurements scaled to 56 heads and 49 blocks yielded:

| Backend | Scaled attention time (s) |
|---|---:|
| Dense INT8 | 36.1 |
| Sol tau=0 | 23.5 |
| Flat FP8 Leaf, group=1, 5120 direct keys | 13.59 |
| Flat FP8 Leaf, group=2, 5120 direct keys | 11.00 |

3.28× vs Dense INT8 and 2.14× vs Sol are scaled attention ratios, not measured full-step or matched-quality ratios. The base microbenchmark uses real captured QKV with a repeated head subset, five warmups and seven timed calls. Short contexts can favor native dense/Sol.

At 40,704 tokens, the 8K-direct-key Leaf64 group=1 relative L2 errors against FP32 dense at blocks 0/24/49 were 5.89%/22.45%/7.25%; Sol tau=0 recorded 2.51%/6.70%/3.46%. Aggressive group=4 sharing caused severe outliers. A matched-quality Pareto frontier remains to be measured.

[Full November 28 report](../research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md).

## 4. Autoregressive decoding

### 4.0 Bonsai 2.5: resident KV and native 256K context

Ternary-Bonsai-2.5-27B PTQ1_0 (5.57 GiB GGUF, dense hybrid with 48 Gated DeltaNet layers and 16 global attention layers) ran fully in VRAM on the same RTX 5070 Ti using Prism llama.cpp. The v5 path uses a two-level macro-page selector, half2 box scoring, adjacent-page halo, six-head shared-KV DP4A/half2 split-K attention and a contiguous causal-mask CPU fast path. The quality-oriented configuration uses page32, budget8192, macro_k160, halo0.12, recent1024 and sink128.

| 244,988-token historical fixture (Q8_0/Q4_0 KV) | Decode tok/s | Prefill tok/s | Questions | Answer groups |
|---|---:|---:|---:|---:|
| Native | 23.89 | 545.42 | 10/11 | 24/25 |
| HTRC v1, budget4096 | 71.93 | 545.45 | 9/11 | 23/25 |
| HTRC v5, page32 budget8192 | **74.04** | 547.97 | **10/11** | **24/25** |
| HTRC v5, page64 budget8192 | 72.82 | 545.97 | 10/11 | 24/25 |

Non-redistributed Russian text corpus with 11 questions, native 262144-token slot, reasoning budget384, prefix reuse on follow-ups. Decode throughput is aggregate generated tokens / generation time. The 3.10× ratio is for the complete v5 profile, not an isolated attention-kernel ablation. Automatic scoring is substring matching of accepted answer groups. The aggregate scores match, but the failed question differs; no universal quality parity follows. The development narrative's 27/28 figure is not supported by the raw automatic scorer, whose per-question fractions sum to 24/25. We publish redacted numeric logs instead of book text or generated reasoning.

Separate llama-bench at 245K (Q8_0/Q4_0): native tg128 24.06 tok/s, v5 tg256 budget6144 77.05 tok/s, budget8192 75.46 tok/s; at 128K, native tg128 36.90 and v5 tg256 budget6144 81.71 tok/s. Different generation lengths limit these profile comparisons. [Bonsai report](../llm/results/BONSAI25.md) · [source and harness](../llm/bonsai25/).

A separate December Prism test on the same GPU measured 141.8 tok/s with built-in MTP at ~3.5K (90.7 without speculation) and 128.9 tok/s with HTRC v5 + MTP at ~13K, with all six retrieval checks and one arithmetic check passing. These are decode-only results at shorter contexts, not a new 245K/256K result. [Numeric summary](../llm/bonsai25/evidence/mtp_decode_20261211.metrics.json).

### 4.1 Inkling-2-Mini

The looped model has eight global attention visits out of 48. The global path uses coordinate bounds of K, normalized GQA group pooling, selected middle pages, exact recent 1024 tokens and sink 128 tokens. Absence of RoPE and relative-bias behavior are model-specific. Coordinate-wise extrema bound the unscaled dot product by sum_i max(q_i kmin_i, q_i kmax_i). Ranking by this bound does not guarantee exact token top-k or bounded output error. The page-bounds idea is known in Quest; the contribution here is model-specific integration and interaction with KV placement.

December 10, RTX 5070 Ti, CUDA 13.2, Windows, Strata, Inkling-2-Mini Q4_K_M and FP8 KV. Decode excludes prefill.

| Context | Dense host KV (tok/s) | HTRC host KV (tok/s) | HTRC recall |
|---|---:|---:|---:|
| 4K | 28.91 | 33.50 | 9/9 |
| 32K | 10.00 | 31.26 | 9/9 |
| 64K | 6.32 | 32.70 | 9/9 |
| 128K | not measured | 31.94 | 9/9 |

64K/128K use page=32, middle budget=4096 and turbo-max, whereas 4K/32K use page=64 and budget=2048. The 5.17× at 64K is a profile ratio, not an isolated HTRC ablation. Dense VRAM KV at 64K ran at 33.44 tok/s with 9/9 recall and different expert placement. Untuned HTRC recovered only 1/9 facts at 64K and 7/9 at 128K within output budget. Tuned recall is one fixture, not general accuracy. No measured dense 128K or full-model 1M result is claimed.

Later profile E adds on-load SF4 (NVFP4) expert repack, saving 2.85 GiB and raising GPU expert count from 2191 to 2670. With HTRC page32/budget4096 and turbo-max, measured decode was 65.65 tok/s on a short query, 42.68 at 4K and 39.88 at 64K; prefill was 955.9 at 4K and 677.8 at 64K. Both retrieval tests passed 9/9. At 64K the combined profile was 6.31× dense host KV and 19% above the earlier dense VRAM KV profile; SF4 and turbo confound isolated attribution. No new 128K result. A separate SF4 + DFlash 2 profile achieved 64.42 at 4K and 36.14 at 16K, both 9/9; these are not HTRC results.

[Implementation](../llm/inkling2-mini/) · [full report](../llm/results/INKLING2_MINI.md).

### 4.2 Qwen4: a strong native sparse baseline

Qwen4-35B-A3B Q4, 32K context, 4096 resident INT8 KV cells and ranked experts:

| Mode | Decode tok/s |
|---|---:|
| Native QSA (warm) | 83.99 |
| QSA+ UVA | 82.21 |
| QSA+ DMA (unbatched) | 47.19 |
| HTRC exact | 51.70 |
| HTRC exact DMA | 56.14 |
| HTRC approximate (lambda=0.125) | 23.81 |

The deterministic shorter-context integration test established token-sequence parity for UVA vs DMA within the same operator, not HTRC vs QSA. The fast-profile run had no missing fixture facts. Unbatched DMA submitted 2199 copy calls per decoded token plus synchronization; approximate HTRC read additional far-cache data. Native QSA remains default. [Qwen4 report](../llm/results/QWEN4.md).

### 4.3 Isolated CUDA results: four-format KV leaf stream

Standalone harness: 128K authoritative host cells, 16K resident cell pool, 4-cell pages and 64-cell leaves. GPU planner parity (30 cases), CLOCK map bijection, zero-eviction overflow fallback, CUDA Graph capture/replay and FP64 oracle for selected decoded-format values passed the recorded tests. This is not equal model accuracy across quantizations.

| KV format | 8 leaves, 0% cold (us) | 8 leaves, 100% cold (us) | 16-leaf overflow (us) |
|---|---:|---:|---:|
| f16 | 24.90 | 105.09 | 106.94 |
| i8 | 25.28 | 68.19 | 64.38 |
| k8v4 | 24.96 | 58.27 | 56.13 |
| q4 | 23.46 | 47.78 | 39.55 |

Times include planner, resolve, copy and selected attention. Peak observed PCIe payload bandwidth about 13.1 GB/s in a larger transfer case. No model throughput claim follows. [Source, raw log and report](../llm/qwen4/kv-leaf-stream/).

### 4.4 Tree512 selector

Separate best-first selector with 64-cell leaves, a budget of 512 IDs including exact recent suffix, bounded expansion and fallback. This is not globally exact top-k. GPU/CPU reference ID parity (0/512 mismatches) held across five tested lengths from 32K to 1M with FP32 and FP16 summary storage. Parallel selection reduced median latency from 99.907 to 31.197 us at 128K (3.20×) and from 94.651 to 30.525 us at 1M (3.10×). These are selector timings, not measured full-model long-context inference. [Tree512 source and report](../llm/qwen4/tree512/).

## 5. Negative findings

- Original hierarchy: offline work reduction did not establish a fast full-video implementation.
- Flat: deep-block errors, aggressive center-sharing outliers, early-step artifacts, and a loss to Sol in the separate HyperFlow warm-step comparison.
- Qwen4: no improvement over warmed native QSA in the measured 8K–32K fast profile.
- Exact-leaf WMMA: 1.40–4.08× slower than vectorized SIMT in five tested shapes. [Report](../llm/results/TENSOR_EXACT_EXPERIMENT_20261208.md).
- RT overlap: 0/24 OptiX cases met the prescribed gate. [Report](../llm/results/RT_OVERLAP_20261208.md).

Rejected kernels are not recommended paths. Adaptive UVA/DMA, KV lookahead, priority replay, VMM, ternary weights and HTRC-aware training remain separate research directions, not measured release claims.

## 6. Related work

[FlashAttention](https://arxiv.org/abs/2205.14135) optimizes exact attention with IO-aware tiling. [VSA](https://arxiv.org/abs/2505.13389) uses coarse-to-fine block selection for video diffusion; Flat retains approximated far contributions and uses an inference-time warmup schedule for VSA-trained weights. [Quest](https://arxiv.org/abs/2406.10774) uses query-aware coordinate extrema for KV pages, directly related to the Inkling bounds path. [SparQ](https://arxiv.org/abs/2312.04985) reduces autoregressive attention traffic by selective fetching. These are related ideas, not evidence of cross-paper speed rankings. Exhaustive prior-art review (including moment/Taylor, hierarchical and low-rank methods) and controlled matched comparisons remain necessary before claiming algorithmic novelty.

## 7. Reproducibility and next steps

Install the CPU reference with python -m pip install -e . and run python -m unittest discover -s tests -v. Those tests cover mathematical identities and dispatch, not CUDA. [Reproducibility notes](REPRODUCIBILITY.md) document dependencies and host integration. LLM overlays need compatible external Strata or Prism llama.cpp with matching preimages. [Provenance](../llm/PROVENANCE.md) and [import manifest](../llm/RESEARCH_PREVIEW_IMPORTS.md) identify source snapshots. Raw private QKV, original video inputs and model weights are not redistributed. All figures are prior recorded measurements on one GPU, not new independent reproduction.

Next steps: public clean-environment benchmark inputs; multi-scene/multi-seed video comparisons with matched quality and memory; ablations of FP8, grouping, exact budget, warmup and memory policy; LLM retrieval, reasoning and perplexity with fixed expert placement, KV format and turbo mode; separate prefill, decode, full pipeline, peak VRAM/RAM and PCIe measurements; additional GPUs and software versions; expanded related-work review. Differentiable backward and [VSA-to-HTRC fine-tuning](HTRC_VSA_FINETUNING_DESIGN.md) are proposals, not training results.

## Conclusion

HTRC has measurable workload-specific advantages rather than universal dense/sparse replacement guarantees. Its strongest findings are long-video feasibility on a 16 GiB GPU, a 3.10× Bonsai v5 decode profile ratio at 245K with matching aggregate fixture scores, and sustained host-KV decode throughput for Inkling-2-Mini. Separate mathematical, video, causal, streaming and selector implementations permit independent replication, improvement and rejection of individual claims.
