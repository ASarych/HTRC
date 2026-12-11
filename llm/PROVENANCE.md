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
