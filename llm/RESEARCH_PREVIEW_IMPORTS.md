# Research preview import manifest

Public main base: 33efed5353af21116b6cf9ea410a0ada4373bb5f. Curated LLM snapshot tree from 0769f7908f82e0bbabd467701b9ab58234edc050 (files only; no experimental history). The Flat GPU path and step-aware API are unchanged.

## Byte-preserved additions

Source prefix: `experiments/htrc_llm/local_qwen4_20261207/` in ComfyNodes. All 18 source blobs matched destination Git object IDs before publication.

| Destination | Source commit | Source blob |
|---|---|---|
| `llm/qwen4/kv-leaf-stream/README.md` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `4798f7e3cb1f33706e6e60879d40661425c03414` |
| `llm/qwen4/kv-leaf-stream/RESULTS_RTX5070TI_20261208.md` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `a1200d129d8041bc7472954880a2e05081ea1a5e` |
| `llm/qwen4/kv-leaf-stream/bench_kv_leaf_stream.cu` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `66ba43a49b2647c5fec92fc7d4702d3016b2f82d` |
| `llm/qwen4/kv-leaf-stream/kv-leaf-stream-results.txt` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `a0858a0c213cb5fe814b6b4613eadfb9ae375a66` |
| `llm/qwen4/kv-leaf-stream/kv_leaf_plan.hpp` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `d2b2d62282a27e9f9c915a85e5cd4a4e0eced8a9` |
| `llm/qwen4/kv-leaf-stream/kv_leaf_stream_cuda.cuh` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `f0c11ff42ca4fb71414c4e9cac3cd88ec75b2a86` |
| `llm/qwen4/kv-leaf-stream/test_kv_leaf_plan.cpp` | `37b131cc486eae310a14e52b93d82ef7b6f02ebe` | `9220384b8fd715a090f2726b2bf20f442cb1d9dd` |
| `llm/qwen4/tree512/RESULTS_RTX5070TI_20261208.md` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `71f231ae8b71dd0c82cade4b1b7c96bec95e82f8` |
| `llm/qwen4/tree512/patches/02-tree-host.patch` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `2d0479e33463680e8d60466f3b39f461b065ecc6` |
| `llm/qwen4/tree512/source/far_attention.cu` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `bb6e89a073238a4c0501bcc79f5d2c40551d6c2d` |
| `llm/qwen4/tree512/source/far_attention.cuh` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `baa2f0ecfe17709ee9d55837bbbc7359d76676d2` |
| `llm/qwen4/tree512/source/htrc_hot_v1.h` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `c69269f53c61691d4120392a91f428b2025403b3` |
| `llm/qwen4/tree512/source/module.cu` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `fbf0e740609b4f86df76e7f53047dd21a8d66377` |
| `llm/qwen4/tree512/source/tree_selector.hpp` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `0d5df14e8ff33d7191b90496d6d647dce627169b` |
| `llm/qwen4/tree512/source/tree_selector_cuda.cuh` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `685820241f9f4e4fb7a84a4adf3ec8f9d1510b73` |
| `llm/qwen4/tree512/tests/tree_selector.cpp` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `b84773c68ec59932119f43d7d266d9154613fd83` |
| `llm/qwen4/tree512/tests/tree_selector_bench.cu` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `6ca58d26c4a98168e4fb76e1ef4dcb6540e74b4a` |
| `llm/qwen4/tree512/tests/tree_selector_smoke.cu` | `9cd30481c39d998ef5467be4f61a6e00e702bce6` | `a64ea2a9300f1d53c3cadc3e2850770ffce2dbac` |

The Tree512 README is new; the historical module reconstruction patch is omitted in favor of final source. Host patch is optional and pinned to older preimages.

Negative findings retained as reports, not rejected kernels:
- WMMA: 70b8a440903d53229167c1cc4a539d0f11a11e54 / source report 23a28bd0816c93adfcc76292094b605664415832.
- RT overlap: be941de82b0882065efac8907f81309499fee4f2 / source report 84944247cff8649799a949e3dc5f541ce11c7a6d (local SDK path may be omitted).

Excluded from the measured preview: GPU-unrun adaptive DMA, lookahead, priority replay and VMM candidates; ternary-weight work; rejected WMMA/RT implementations; raw private captures, model weights and unrelated files. No changes to default attention or validated overlay. New CPU/compiler/GPU verification is UNRUN. Historical reports retain their individual scope and results.

## Additional measured LLM models

See [Bonsai and Inkling update provenance](PROVENANCE.md#bonsai-v5-and-inkling-update) for source identities, public edits and numeric evidence. The newer Prism refresh and MoE candidates remain excluded (GPU UNRUN).
