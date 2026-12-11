# Snapshot provenance

Imported from the author's development repository (ComfyNodes). The development history is not imported.

| Source | Commit |
|---|---|
| Qwen4 | `7b2b787892c463f38d49a894295ed7ba23bb67c5` |
| Inkling-2-Mini | `e1903bd68e3c93a76afe99a1685ae2ff930d27c2` |

Qwen4 source prefix: experiments/htrc_llm/local_qwen4_20261207/. Mini source prefix: experiments/htrc_llm/inkling2_htrc_20261210/.

Source files preserved byte-for-byte except Mini benchmark harness: local executable, model, tokenizer and output paths made configurable and hardcoded CUDA PATH removed. Reports edited only for public paths, links and explicit measurement limits; numeric measurements preserved.

Original blobs for the three edited files:

- Mini harness: d9c81a6d15b3c0eb7c3a738f37be07930a2443d0
- Mini report: 12afc9639a663446aee19408406cbba78974381a
- Qwen4 report: f96d992c2605893b9863ca976e5f1b4b67e798f5

57 copied files match their original Git blob SHA. New documentation is not an upstream measurement. No new GPU or compiler execution was performed for this publication. Runtime build, integration and benchmark reproduction from this branch: UNRUN. Source reports record prior GPU measurements only. External Strata is required and is not redistributed as a complete engine.

## December 11 research preview extension

See [import manifest](RESEARCH_PREVIEW_IMPORTS.md) for exact source blobs. Separate measured streaming and selector fixtures are retained without replacing the older live-model overlay. No fresh compiler/GPU execution.

## Bonsai v5 and Inkling update

Source commit: ASarych/ComfyNodes@9cd30481c39d998ef5467be4f61a6e00e702bce6. Bonsai source prefix experiments/htrc_llm/bonsai25_htrc_20261210/; host PrismML-Eng/llama.cpp@bf8c069fde8c4a1b89f054cdde98577a54c557a9. Inkling source prefix experiments/htrc_llm/inkling2_htrc_20261210/.

| Public file | Original blob | Treatment |
|---|---|---|
| bonsai25/fattn-htrc.cuh | 708e6bd027f0c20ae24fcd04959e281826c6fdd3 | exact copy |
| bonsai25/prism_llama_htrc.patch | a035ea40dd2ddb8b354852a39ba2f3ac2e2d7cd9 | exact copy |
| bonsai25/bench_synthetic_256k.py | — | synthetic public fixture; distinct from the historical corpus |
| results/BONSAI25.md | bf3a1cefca42d8bf505c1d52974df91fc84f436d | public summary; score totals and prefill corrected against JSON |
| bonsai25/evidence/results_books_256k.metrics.json | 86ae9e3decb75fba79c0ccf2611b8fc592d1579a | numeric fields, scores only |
| bonsai25/evidence/results_books_256k_v5.metrics.json | 91d1b8d8b42e31c63ce573a9c7101b26d1c8d347 | numeric fields, scores only |
| bonsai25/evidence/results_books_256k_v5_p64.metrics.json | 79b3a6fc329ae3c641d2db003829e7d91c42ec93 | numeric fields, scores only |
| inkling2-mini/ink_htrc.cuh | 6525a9d25722376898f61c76b64f564c25024f48 | exact copy |
| inkling2-mini/ink_runner_htrc.patch | 5572aa5660ba3496117716990d56e8070f6fe0c9 | exact copy |
| inkling2-mini/run_inkling_suite.py | 7f3e2df41f02d1f2a177831aed17a5b12d481281 | preserve latest draft counters; portable paths |
| results/INKLING2_MINI.md | 851af4011a49b487bc0374f1bc3a174c634551ca | add measured SF4 and DFlash profiles separately |

No original books, generated reasoning, private paths, unbuilt Prism refresh/MoE patches or model weights imported. New GPU/compiler/runtime tests UNRUN. Numeric Bonsai score totals recomputed from stored frac_content; 24/25 native and v5, 23/25 v1. Source narrative 27/28 not used as verified result.
