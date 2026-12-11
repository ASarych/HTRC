# Ternary-Bonsai-2.5-27B: HTRC v5 at native 256K context

Recorded December 10–11, 2026; RTX 5070 Ti 16 GiB, Windows, SM120a. Model PTQ1_0 GGUF (5.57 GiB), 26.90B dense hybrid qwen35, 48 Gated DeltaNet layers and 16 global attention layers; 24 Q / 4 KV heads, head dimension 256. All model and KV data resident in VRAM. PrismML-Eng/llama.cpp pinned to bf8c069fde8c4a1b89f054cdde98577a54c557a9 with CUDA Graphs enabled.

## Decode benchmarks (tokens/s)

| KV format | Context | Native tg128 | HTRC v1 tg128 | Ratio |
|---|---:|---:|---:|---:|
| Q8_0/Q8_0 | 4K | 96.48 ± 1.39 | 96.98 ± 2.41 | 1.01 (native fallback) |
| Q8_0/Q8_0 | 32K | 84.68 ± 1.19 | 88.06 ± 2.57 | 1.04 |
| Q8_0/Q8_0 | 64K | 75.18 ± 0.76 | 85.37 ± 1.90 | 1.14 |
| Q8_0/Q8_0 | 128K | 61.40 ± 0.66 | 79.32 ± 2.43 | 1.29 |
| Q8_0/Q4_0 | 64K | 53.28 ± 0.81 | 86.16 ± 2.47 | 1.62 |
| Q8_0/Q4_0 | 128K | 36.90 ± 0.32 | 80.57 ± 1.55 | 2.18 |
| Q8_0/Q4_0 | 245K | 24.06 ± 0.08 | 69.80 ± 4.98 | 2.90 |

v5 tg256, Q8_0/Q4_0: budget 6144 gives 81.71 tok/s at 128K and 77.05 at 245K; budget 8192 gives 75.46 at 245K. Reported ratios to the earlier tg128 baseline are 3.20 and 3.14 at 245K, respectively; test generation lengths differ, so these are profile comparisons rather than matched tg256 ablations.

## Historical non-redistributed corpus, 244,988 tokens

Eleven Russian questions on a non-redistributed text corpus, native 262144-token context slot, Q8_0/Q4_0 KV, reasoning on, budget 384. Follow-up requests reuse the prefix cache. Average decode throughput is total generated tokens divided by total reported generation time, excluding prefill. Scores are the harness's case-normalized substring checks against groups of accepted answers, not a human evaluation.

| Profile | Decode tok/s | Prefill tok/s | Full questions passed | Matched answer groups |
|---|---:|---:|---:|---:|
| Native | 23.89 | 545.42 | 10/11 | 24/25 |
| v1, page32 budget4096 | 71.93 | 545.45 | 9/11 | 23/25 |
| v5, page32 budget8192 | **74.04** | 547.97 | **10/11** | **24/25** |
| v5, page64 budget8192 | 72.82 | 545.97 | 10/11 | 24/25 |

The best scored v5 configuration achieved 3.10× the native decode throughput, with equal aggregate scores on this fixture, but different failed questions. This does not establish general quality parity. The original narrative report stated 27/28 and 25/28 sub-facts; these counts are not supported by the saved automatic scorer fields. The public table uses their recomputed totals (24/25, 23/25). The raw metrics also supersede the rounded common prefill estimate in the narrative.

### Evidence

- [Native and v1 numeric logs](../bonsai25/evidence/results_books_256k.metrics.json)
- [v5 page32 numeric log](../bonsai25/evidence/results_books_256k_v5.metrics.json)
- [v5 page64 numeric log](../bonsai25/evidence/results_books_256k_v5_p64.metrics.json)

Logs preserve timing, token counts, and per-question scores, omitting generated answer/reasoning text and question text. The corpus is not redistributed.

## Implementation

v5 combines a two-level macro-page selector (16 leaf pages per macro-page, half2 box scoring), adjacent-page halo, six-head shared-KV DP4A/half2 split-K attention and a contiguous causal-mask CPU fast path. Page32, budget8192, macro_k160, halo0.12, recent1024, sink128 and lambda1 are the reported quality-oriented settings. Speed improvement is for the complete v5 profile, not an isolated selector ablation. This is sparse block selection, not a proof of exact dense attention.

[Source, pinned host patch and benchmark harness](../bonsai25/README.md). No new GPU/build run accompanies publication. These implementation notes describe the 245K test above, not the newer MTP configuration below.

The public synthetic runner is a separate fixture. The measurements above are unchanged historical results, not synthetic-run results.

## December 11: built-in MTP speculative decode

Live results on RTX 5070 Ti 16 GiB, Windows, December Prism `cefef7c9`, Bonsai 2.5 27B `PTQ1_0-mtp.gguf`, Q8_0/Q4_0 KV, temperature 0 and reasoning off. On the ~3.5K-token text-analysis fixture (400 generated tokens), the reported decode rates were:

| Mode | Decode tok/s | vs. no speculation |
|---|---:|---:|
| No speculation | 90.7 | 1.00× |
| N-gram (`ngram-mod`) | 84.2 | 0.93× |
| MTP, draft max 3 | 131.7 | 1.45× |
| MTP, draft max 5 | 141.8 | 1.56× |
| MTP, draft max 8 | 135.5 | 1.49× |

The MTP rows use `--spec-type draft-mtp` and `--spec-draft-p-min 0.1`. On a separate ~13K retrieval fixture, **HTRC v5 (budget 4096) + MTP (draft max 5) reached 128.9 tok/s**, versus a cited earlier reference of 80.4 tok/s. It passed all six retrieval checks and the arithmetic check. The 13K comparison is not a matched ablation of MTP alone.

These are decode rates, excluding prefill and startup. They do not replace the 245K result above: MTP at 245K/256K was not verified by this evidence. [Numeric summary from the pinned live report](../bonsai25/evidence/mtp_decode_20261211.metrics.json). No prompts, source text or generated responses are included.
