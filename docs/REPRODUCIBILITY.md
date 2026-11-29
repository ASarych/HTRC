# Reproducibility and scope

## Current release

The current public HTRC inference implementation is the opt-in Flat FP8 Leaf
operator in `h3/htrc_flat_fp8_leaf.py`, with the 3D cube permutation and the
step-aware entry point in `h3/inference.py`. The public kernel is already
present; the full private H3/ComfyNodes model loader, memory manager, sampler,
and video decoder are not included. The entry point is an integration aid,
not an independently GPU-validated complete inference pipeline.

The [November 28 evidence](../research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md)
records the actual 124-frame FastH3 Trim A/B with two dense INT8 steps,
the separate 260-frame experiment, HyperFlow video comparisons, and kernel
scaling measurements. Use the exact checkpoint, input, seed, sampler,
resolution, steps, and software/hardware versions for reproduction.

For a VSA-trained FastH3 checkpoint, every attention call at sampler steps
0 and 1 must use full-connectivity dense attention; step 2 onward uses
3D-grouped HTRC. The matched eight-step comparison uses that policy for
both native VSA and HTRC. The 260-frame test is separate evidence; the
report does not document a matched two-dense-step 260-frame comparison.
The public entry point requires explicit sampler step indices, not block
counts, and rejects missing/invalid VSA video layout. The host must
budget dense warmup separately and preserve model-specific semantics.
`APL_HTRC_DENSE_STEPS=2` belongs to the original host integration, not
the low-level HTRC operator.

## Verification levels

1. CPU NumPy reference: install with `python -m pip install -e .`, run
   `python -m unittest discover -s tests -v` and `python examples/demo.py`.
   It demonstrates exact log-partition, gradient, Hessian, value and
   value-Jacobian identities; it does not validate the original B16 RRC3
   leaf law, FP8 or Triton runtime.
2. CPU dispatch tests: `python -m unittest discover -s tests -p test_inference.py -v`.
   These use mock backends to check the step policy and shape/layout
   contracts, not CUDA or actual video generation.
3. GPU operator: requires compatible CUDA, torch and Triton; Comfy Kitchen
   provides the default dense INT8 backend. The November report records
   torch 2.12.1+cu130 and Triton 3.6.0 on an RTX 5070 Ti (SM120, 16 GiB).
   `tools/benchmark_h3_flat_fp8_leaf_scaling.py` defaults to plan-only;
   real capture inputs and compatible dependencies are needed to execute.
4. Full video: the published timing/quality results are observations from
   the original runtime, not fresh independent reproductions using this
   repository alone. The original telemetry, prompts, video files and
   checkpoint weights are not redistributed. Reconstruct the model,
   QKV/layout protocol, residency policy, sampler and decoding conditions
   before comparing. One recorded run is not a statistical estimate across
   scenes or seeds. Reserve is not total VRAM usage.

## Historical paths and provenance

The original hierarchical code (`h3/htrc_live.py`, `h3/htrc_executor*.py`,
`h3/rrc3_kernels.py`) is archival research. The early 243-frame, 56-head
canary (~170 s) measured one block, not a full step. The original Flat
implementation (`h3/htrc_flat.py`, `h3/htrc_flat_triton.py`,
`h3/htrc_flat_runner.py`) achieved ~24–25 s per warm denoising step on
124 frames on 2026-10-02. That is historical evidence, not the newest
performance or a speedup claim against a matched-quality baseline.
See [October results](evidence/FLAT_HTRC_END_TO_END_2026-10-02.md).

The public repository was formed by copying selected source files, not
private Git history. Historical ComfyNodes origin tips:

- Hierarchical mathematics: `542a0d3e68aff62cfd910a967b2e7cf3ac760d46`.
- Earlier runtime experiments: `79c5d494adc26a2410422f79a49355996e1948af`.
- October Flat run: `571a7a3e6cbc7c76112ca21ea5d4f2a21a3d649f`.

The 2026-11-28 public state including FastH3 A/B documentation is
`07e6f48ba66f7444c36744e6ae84af94dfefe1fe`. The subsequent publication
cleanup adds the step-aware adapter and mock tests without changing
the measured GPU kernels. It does not represent a fresh GPU run.
