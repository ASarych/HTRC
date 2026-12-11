# HTRC — Hierarchical Tilted Routed Collapse

> **Research Preview (2026-12-11):** [Technical article](docs/HTRC_RESEARCH_ARTICLE.md) · [LLM code and benchmarks](llm/README.md) · [import provenance](llm/RESEARCH_PREVIEW_IMPORTS.md).
>
> **LLM headline:** [Bonsai 2.5 v5](llm/results/BONSAI25.md) — 23.89 → 74.04 tok/s (3.10×) at 245K corpus tokens, 10/11 questions and 24/25 automatic answer groups in both profiles. [Inkling-2-Mini](llm/results/INKLING2_MINI.md) — SF4 + HTRC: 39.88 tok/s at 64K with host KV; earlier 128K run: 31.94 tok/s. All measured on RTX 5070 Ti 16 GiB; not general quality parity.

**Experimental attention research for long video sequences on consumer GPUs.**
HTRC explores approximate attention using routed exact key blocks and compact
statistics for the remaining keys. This release includes the original hierarchical
research, its mathematical reference, and the faster, tree-free **Flat HTRC FP8
Leaf** inference path. The latest measured configuration uses 64-token leaves,
FP8 value products, normalized softmax-mass routing and 3D video token grouping.

## Results (2026-11-28)

All video measurements below were recorded on a GeForce RTX 5070 Ti (16 GiB,
SM120) in the original ComfyNodes/ComfyUI H3 runtime. They are reported experimental
observations, not independent reproductions from this standalone repository.

### FastH3 Trim: actual video inference

Direct A/B on the **VSA-trained FastVideo FastH3 Trim NVFP4** checkpoint
(`fastvideo_fasth3_trim_8step_nvfp4.safetensors`), 1344 × 768, 124 frames,
40,756 tokens, 56 heads, 42 blocks, 8 res_multistep denoising steps, I2V, seed
424242. Both recommended configurations run the first two high-noise steps
with full-connectivity dense INT8 attention.

| Attention | 8-step denoise | Steady-state steps 4–8 | Runtime VRAM reserve | Forced contractions |
| --- | ---: | ---: | ---: | ---: |
| Native VSA, keep=10% | 124.6 s | 9.29 s/step | 6.22 GiB | 5 |
| **Flat HTRC FP8 Leaf, 3D + 2 dense steps** | **113.3 s** | **8.62 s/step** | **2.80 GiB** | **0** |

This is **9.1% less denoising time** and **55% less runtime VRAM reserve** in
this recorded comparison. Reserve is not total VRAM consumption; denoising
time excludes the rest of the video pipeline. The comparison is not an
equal-quality claim: the HTRC video had PSNR 16.32 dB / SSIM 0.4862 relative to
VSA, while visual inspection found no duplicated characters and similar scene
and choreography. Starting sparse at step 0 instead produced duplication
in the same scene; do not use that configuration as the VSA default.

### Longer video on the same 16 GiB GPU

Separate 260-frame FastH3 Trim test (1344 × 768, 78,898 tokens, 8 steps):

| Attention | Outcome |
| --- | --- |
| Native VSA | Block-0 memory admission denied (12.54 GiB required, 11.61 GiB free) |
| Flat HTRC FP8 Leaf + 4×4×4 3D grouping | **Completed in 290 s**; warm steps averaged 26.6 s |

The 3D grouping restored sharper outlines and coherent motion compared with
1D grouping in this run. The report does not establish a matched 260-frame A/B
with the two-step dense warmup, nor prove that every 260-frame workload fits.

### Attention scaling (kernel timing, not full denoising)

At 81,920 tokens, 56 heads, on the same GPU, measured single-block attention
times scaled to 49 blocks:

| Backend | Attention time (49-block equivalent) |
| --- | ---: |
| Dense INT8 | 36.1 s |
| Sol, tau=0 | 23.5 s |
| Flat HTRC FP8 Leaf, group=1, 5,120 exact keys | 13.59 s |
| Flat HTRC FP8 Leaf, group=2, 5,120 exact keys | 11.00 s |

The last configuration is 3.28× faster than Dense INT8 and 2.14× faster
than Sol tau=0 on this attention measurement, **not** on the whole video
pipeline and not at matched output quality. Sharing centers (group=2) can
increase approximation error. The recommended starting configuration is group=1.

On the separate 124-frame HyperFlow 14B NVFP4 test (6 Euler steps, 49 blocks),
warm steps 2–6 totaled approximately 76 s for Dense INT8, 60 s for Sol tau=0,
and 63 s for FP8 Leaf v3; HTRC did not beat Sol on the full warm-step sum.
First-step JIT overhead and residency-induced timing spikes are documented
in the report. Older October runs and the hierarchical implementation are
historical evidence, not the current performance headline.

See the [full November report](research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md)
for conditions, ablations, quality metrics, and negative results.

## Inference: using the public kernel

The self-contained **attention operator** is in
[`h3/htrc_flat_fp8_leaf.py`](h3/htrc_flat_fp8_leaf.py).
The H3 live adapter is in [`h3/htrc_flat_live_backend.py`](h3/htrc_flat_live_backend.py).
A small [step-aware inference entry point](h3/inference.py) is provided for
integrators; it does not require copying the private ComfyNodes model loader
or residency manager. It is not a full model loader, ComfyUI custom node,
sampler, VAE, or standalone video generator.

GPU dependencies: a CUDA-capable NVIDIA GPU supporting the selected INT8/FP8
Triton kernels, compatible PyTorch and Triton, and Comfy Kitchen for the
default dense INT8 backend. Reported measurements used torch 2.12.1+cu130,
Triton 3.6.0, and SM120. Other GPUs and versions are unvalidated.
The CPU-only reference install below does not install these GPU dependencies.
Run the GPU integration from the repository root (or add it to PYTHONPATH).

**FastH3 VSA checkpoints: mandatory two-step dense warmup.** Pass the actual
zero-based denoising step from the sampler, not an attention-call counter.
All blocks and repeated calls at step 0 or 1 must use dense attention;
step 2 onward uses HTRC. Reset the index for each run. This is the policy
validated for the reported eight-step FastH3 comparison; other schedules
need validation. The integration must budget dense warmup memory separately.

```python
from h3.inference import attention_bthd

# Inside the host model's attention call:
# q, k, v: post-projection/post-RoPE CUDA BF16 [1, H, S, 128]
# denoise_step: zero-based sampler step, shared by all blocks
# h3_layout: actual current H3 layout (see below)
out = attention_bthd(
    q, k, v,
    heads=q.shape[1],
    checkpoint_family="vsa",
    step_index=denoise_step,
    layout=h3_layout,
    mode="balanced",
)
# out: [1, S, H, 128], ready for the host's output projection
```

By default, the warmup calls `comfy_kitchen.int8_attention` and converts its
BHSD output to BTHD. Pass `dense_attention=your_native_dense_bthd` to use the
host's own full-connectivity dense backend (same input/output contract).
For a dense-trained checkpoint use `checkpoint_family="dense"` to opt into
HTRC from step 0; this is a different experiment, not a VSA schedule.

The H3 layout must describe the actual token order: `seq_len`,
`signature=(..., latent_t, latent_h, latent_w, ...)`, and
`segments=[(start, end, kind), ...]`. The video token grid is
`(latent_t, latent_h//2, latent_w//2)`; its segment length must match.
The VSA path rejects missing or invalid video geometry instead of silently
using 1D grouping. The entry point is for unmasked self-attention with
batch size 1 and head dimension 128 only. The host still owns memory
admission, projection, scheduler and model integration.

For an existing compatible ComfyNodes runtime that exposes the documented
environment switches, the equivalent **VSA** configuration is:

```powershell
$env:APL_HTRC_FLAT_DISPATCH = "fp8_leaf"
$env:APL_HTRC_DENSE_STEPS = "2"
$env:APL_HTRC_FP8_TILE3D = "1"
$env:APL_HTRC_FP8_EXACT_KEYS = "5120"
$env:APL_HTRC_FP8_HEAD_GROUP = "4"
$env:APL_HTRC_FP8_GROUP = "1"
$env:APL_HTRC_FP8_SEL_MODE = "mass"
```

`APL_HTRC_DENSE_STEPS` is a **host runtime** switch, not read by the
standalone kernel. The public step-aware entry point enforces the VSA
warmup directly; it does not require that environment variable. The kernel's
low-level direct API does not enforce any sampler schedule. Existing legacy
eager/graph defaults remain unchanged.

Use 8,192 exact keys when tighter trajectory matching is more important
than speed; quality and performance must be evaluated for the chosen
checkpoint and scene. The faster group=2 variant and other settings are
experimental, not recommended defaults for VSA.

## CPU reference and tests

The independently testable NumPy reference demonstrates exact attention
statistics and tree aggregation identities, not the FP8 GPU implementation.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

The tests include CPU-only dispatch-policy checks (including two initial
dense steps for VSA) and mathematical reference tests. They do not validate
GPU kernels, checkpoint integration, or video quality. Additional FP8 math
and contract checks are in `tools/test_h3_flat_fp8_leaf_cpu.py` (requires torch).
See [reproducibility and scope](docs/REPRODUCIBILITY.md).

## Theory, history and limitations

At scaled query s, define L(s)=log sum exp(s·k), and u(s)=E[V] under the
normalized attention distribution. The gradient and Hessian of L are
E[K] and Cov(K,K); the Jacobian of u is Cov(V,K). These are exact identities.
At a shared expansion point, parent statistics combine with child softmax
mass weights and the law of total covariance. A finite Taylor approximation
away from that point is not exact, and the original mass-based opening
criterion is a heuristic, not a rigorous global error bound.

- [Theory and derivations](docs/theory/) and [flat operator semantics](docs/theory/FLAT_HTRC_OPERATOR.md).
- [Historical experimental evidence](docs/evidence/) and [GPU research](research/).
- [October 2 full-video Flat results](docs/evidence/FLAT_HTRC_END_TO_END_2026-10-02.md).
  The old ~24–25 s/step result is a historical Flat configuration, not the
  current fastest FP8 Leaf configuration.
- The early hierarchical prototype (~170 s for one block) is not a
  complete denoise-step measurement. Its 18.99× offline work reduction
  was not a GPU speedup. The hierarchical and Flat algorithms are distinct.
- The original publication preserved selected files from ComfyNodes, not its
  private Git history. The GPU kernels and historical evidence are public;
  checkpoint weights, raw private QKV captures, original prompts, model
  loader, full application and unrelated research are not redistributed.

Open research: broader multi-scene, multi-seed quality/latency evaluation,
independent reproduction, integration with memory admission, and HTRC-aware
fine-tuning ([proposed VSA → HTRC fine-tuning design doc](docs/HTRC_VSA_FINETUNING_DESIGN.md)).
LoRA/QKVO adaptation and a differentiable backward path are proposed next steps,
not completed capabilities. No claim of universal speedup, equal quality, or
production readiness.

## License

[MIT](LICENSE). See the original files and dependencies for applicable
third-party notices. Historical source provenance is preserved in
[reproducibility notes](docs/REPRODUCIBILITY.md).
