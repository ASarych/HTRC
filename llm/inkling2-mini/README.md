# Inkling-2-Mini: block-sparse global attention

The CUDA implementation replaces eligible single-token decode attention at the eight global visits, keeping sliding-window attention native. No RoPE and a zero relative-bias tail beyond 1024 allow a key bounding-box upper bound for middle pages; ranking by this bound is still an approximate selection, not proof of dense output equivalence.

## Integrate

Requires a compatible external Strata Inkling-2 runtime (recorded executable strata-inkling 0.1.74), CUDA 13.2 and SM120. Exact upstream commit for this host was not recorded in the source report.

Copy ink_htrc.cuh to engine/src/inkling2/cuda/ in an isolated Strata checkout. Check ink_runner_htrc.patch using git apply --check, then apply it from the checkout root and rebuild the native executable. Do not force a mismatched patch.

## Measured configuration

| Environment | Value |
|---|---|
| STRATA_INK_HTRC | 1 |
| STRATA_INK_HTRC_PAGE | 32 |
| STRATA_INK_HTRC_BUDGET | 4096 |
| STRATA_INK_HTRC_SINK | 128 |
| STRATA_INK_HTRC_RECENT | 1024 |
| STRATA_INK_GGUF_COMPACT | 1 |
| STRATA_INK_TIER | 0 |

The tuned reported profile also uses turbo-max, FP8 KV and chunk 256. Enable only for supported geometry. Default native path remains available.

## Benchmark harness

Install Python tokenizers, provide your own executable, GGUF and tokenizer; CUDA DLL paths must already be configured. Example (paths are placeholders):

```sh
python run_inkling_suite.py --exe PATH_TO_EXE --gguf PATH_TO_GGUF --tokenizer PATH_TO_TOKENIZER --output-dir results --max-context 131072 --lengths 64000,128000 --env STRATA_INK_HTRC=1 --env STRATA_INK_HTRC_PAGE=32 --env STRATA_INK_HTRC_BUDGET=4096
```

This command illustrates the harness interface, not an exact replay of the turbo-max profile. Supply matching runtime-specific turbo options separately. Repeat with HTRC disabled and otherwise matched settings for ablation.

See [full measured results](../results/INKLING2_MINI.md). Contexts beyond 128K and broader quality tasks remain unverified.

## Later profile E (SF4)

The external host must support STRATA_INK_REPACK_SF4=all and turbo-max. See the updated [results](../results/INKLING2_MINI.md#6-later-measured-profiles-sf4-repack-and-speculative-decoding): 39.88 tok/s at 64K and 42.68 at 4K, 9/9 fixture facts. The latest harness also parses DFlash draft counts, which are not HTRC results.
