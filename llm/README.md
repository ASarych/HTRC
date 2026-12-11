# HTRC for language models

**CUDA attention research · long context · consumer GPUs**

A curated source snapshot of the latest measured LLM implementations. HTRC uses selected exact blocks and compact key statistics to reduce the cost of attention over nonresident KV caches. The model-specific operators are not interchangeable.

## Results at a glance

NVIDIA GeForce RTX 5070 Ti (16 GiB), Windows, CUDA 13.2. Measurements recorded 2026-12-10 in Strata. Decode tokens/s; prefill excluded.

| Model / context | Native | HTRC | Result |
|---|---:|---:|---|
| Inkling-2-Mini, 64K, FP8 host KV | 6.32 | **32.70** | 5.17× observed profile ratio; 9/9 facts |
| Inkling-2-Mini, 128K, FP8 host KV | ~3.4 (estimated) | **31.94** | 9/9 facts; no measured dense baseline |
| Qwen4-35B-A3B, 32K, INT8 streamed KV | **83.99** | 56.14 (exact + DMA) | −33.2% |
| Qwen4-35B-A3B, 32K, QSA+ UVA | **83.99** | 82.21 (QSA+) | −2.1%; native QSA retained |

The tuned Mini profile also enables turbo-max and changes page/budget settings; the profile ratio is not an isolated HTRC ablation. At 64K, native dense VRAM-KV reaches 33.44 tok/s. The main benefit of HTRC here is sustaining throughput with host-resident KV. At 128K, no comparable dense VRAM measurement was recorded.

### Inkling-2-Mini: decode throughput

| Context | Dense host KV | HTRC host KV | Recall (HTRC) |
|---|---:|---:|---:|
| 4K | 28.91 | 33.50 | 9/9 |
| 32K | 10.00 | 31.26 | 9/9 |
| 64K | 6.32 | 32.70 | 9/9 |
| 128K | not measured | 31.94 | 9/9 |

4K/32K HTRC rows use page 64, budget 2048; 64K/128K use page 32, budget 4096, turbo-max. Recall is a nine-fact retrieval fixture, not a general accuracy benchmark.

## Implementations

- [Inkling-2-Mini](inkling2-mini/README.md): block-sparse global attention with key bounding boxes, GQA group pooling, an exact recent window and initial sink tokens. Eight global attention visits; the other sliding-window visits remain native.
- [Qwen4](qwen4/README.md): L64 streaming ABI V2, resident / mapped-host / DMA-staged KV readers, exact and approximate modes, and native QSA+ integration. Qwen already has a strong native sparse Top-2048 baseline; HTRC is not the default or a speed improvement at measured lengths.

## Evidence and reproducibility

- [Inkling-2-Mini benchmark report](results/INKLING2_MINI.md)
- [Qwen4 benchmark report](results/QWEN4.md)
- [Snapshot provenance and validation limits](PROVENANCE.md)

No model weights, binaries, intermediate experiment variants or development histories are imported. The source requires a compatible external Strata checkout and model artifacts. Published measurements are prior runs, not an independent reproduction in this repository. No claim of verified 1M-token inference or general quality parity.

## Separate measured CUDA fixtures (December 8)

- [Four-format KV streaming](qwen4/kv-leaf-stream/): 128K host / 16K resident fixture, GPU planner, CLOCK, overflow fallback, graph and selected-attention oracle gates passed.
- [Tree512](qwen4/tree512/): 3.20× selector speed ratio at 128K, matching reference IDs on fixtures up to 1M; not a live-model result.
- Negative findings: [WMMA](results/TENSOR_EXACT_EXPERIMENT_20261208.md), [RT overlap](results/RT_OVERLAP_20261208.md). Neither rejected candidate is integrated.

[Technical article](../docs/HTRC_RESEARCH_ARTICLE.md) · [import manifest](RESEARCH_PREVIEW_IMPORTS.md).
