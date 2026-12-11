# Bonsai 2.5 / Prism llama.cpp: measured HTRC v5

[Measured results](../results/BONSAI25.md), including 74.04 tok/s at 245K corpus tokens versus 23.89 native on RTX 5070 Ti 16 GiB, with equal aggregate automatic fixture scores. A separate December run measured **141.8 tok/s with built-in MTP at ~3.5K** and **128.9 tok/s with HTRC v5 + MTP at ~13K**. These are decode-only measurements at different context lengths, not 256K results.

## Integration

Use a separate clean PrismML-Eng/llama.cpp checkout pinned to bf8c069fde8c4a1b89f054cdde98577a54c557a9. Copy fattn-htrc.cuh to ggml/src/ggml-cuda/fattn-htrc.cuh; run git apply --check on prism_llama_htrc.patch, then apply if exact. Build with GGML_CUDA=ON, GGML_CUDA_GRAPHS=ON and the compatible SM120a toolchain. Do not apply blindly to newer Prism. This snapshot is opt-in, single-sequence decode; no default changes. Current standalone build/reproduction UNRUN.

## Benchmark

The public harness generates a synthetic maintenance register with 11 lookup questions. Supply a compatible model and built llama-server; no source text files are needed. This fixture is distinct from the non-redistributed corpus behind the historical metrics and does not reproduce their quality scores.

```sh
python bench_synthetic_256k.py --server PATH_TO_SERVER --model PATH_TO_GGUF --htrc-page 32 --htrc-budget 8192 --htrc-macro-k 160 --htrc-halo 0.12 --modes htrc,base --out results_synthetic_256k.json
```

The harness sets HTRC environment variables and records per-question scores and timing. Use --modes htrc with --htrc-budget 4096 to reproduce the v1 profile only with the matching historical v1 build; the supplied header is v5. Use page64 for the alternative v5 profile. The fixture checks answer substrings, not broad comprehension or exact logits. It launches a local server/GPU and is intended for explicit manual execution only.

The harness uses the measured v5 settings by default and logs macro/halo settings. No source texts, model weights or binaries are included.
