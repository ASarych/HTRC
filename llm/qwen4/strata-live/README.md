# Strata Live / DeepThink (experimental)

Engine base: [Niko1221/Strata at 209be8e612f987e3f1ccb76f74e2dd16368106eb](https://github.com/Niko1221/Strata/commit/209be8e612f987e3f1ccb76f74e2dd16368106eb), MIT. This independent overlay captures the tested Windows SM120 host sources including the local HTRC integration. Do not apply it on top of the older three-patch HTRC overlay. No binary, weights, prompts from live sessions, or private inputs are included.

## Apply and build

On a dedicated checkout pinned to the base above, preserve LF and run:

    git -c core.autocrlf=false apply --check /path/to/upstream.patch
    git -c core.autocrlf=false apply /path/to/upstream.patch

Put the supplied htrc_hot_v1.h in engine/src/kernels/cuda/htrc or on the host include path. Build the CUDA engine for SM120 with STRATA_HTRC_PREFILL=ON, rebuilding the affected consumers together. The experimental Flat256 module source is supplied separately; build it against the matching v1 header and opt in via the existing module selector if testing that route. The original EXE reused existing libraries and a prebuilt verifier; a complete clean CUDA rebuild from this published bundle has not been run. The source manifest records SHA-256 before and after applying the patch, using LF.

## DeepThink runner

Set STRATA_LIVE_EXE to the resulting executable and STRATA_TOKENIZER_DIR to the patched checkout's terminal/tools. Make the CUDA runtime available on PATH and use Python with the Strata tokenizer dependencies. The runner accepts a local GGUF for tokenizer metadata and the engine's usual --pack and --batch arguments:

    python Strata-DeepThink.py MODEL.gguf --pack PACK --batch 2
    python test_deepthink.py

Submit one JSON object per line, for example: {"deepthink":2}, then {"prompt":"Explain two ways to check if a number is prime.","branch_tokens":128,"max_new":256}. Use {"deepthink":0} to return to single-session mode. Text-only, one GPU; use plain batch, not --batch-mtp, batch DFlash2, or pipeline. Branch state is isolated, not reused across requests. Prefill/first tokens enter sequentially; subsequent active slots use a shared decode window. A final request synthesizes the branches. Ineligible/partial windows are rejected rather than silently labeled parallel.

## Verification and limitations

The local build passed 35 live-control checks, eight CPU suites, synthetic KV growth from 4,096 to 65,536 cells and 1,224 comparisons between streamed and resident KV. The CPU fake-engine test covers 2-8 slots, isolation, reordered completions, synthesis and rejected partial windows; it was rerun for this package. These are not real-model tests. VRAM, throughput, numerical isolation on real weights and synthesis quality remain unverified.

Adaptive MTP is separate from DeepThink. The branch batch uses no speculative drafts; ordinary generation and synthesis can use a compatible draft path. Strata already has its own draft machinery and separate resident-growth and host-streaming KV modes. The live context setting is a logical budget within the started allocation; YaRN is launch-time, physical KV format cannot be hot-swapped, and Flat256 with MTP is not supported by this verifier.
