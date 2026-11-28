# HTRC — Hierarchical Tilted Routed Collapse

**Public research release of the HTRC attention family: hierarchical HTRC, measured flat HTRC, mathematical reference, derivations, and empirical results. Experimental; not a drop-in production attention backend.**

This repository preserves HTRC theory, derivations, original experimental PyTorch/Triton code, an independently testable NumPy mathematical reference, and historical evidence. It excludes the full ComfyUI application, model checkpoint weights, raw private QKV captures, prompt files and unrelated research. **Two HTRC-family variants are included: hierarchical HTRC and the faster measured, tree-free flat HTRC operator.**

## Getting started

The CPU mathematical reference can be installed without ComfyUI or a GPU:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/demo.py
```

The `h3/` PyTorch/Triton implementations are **archival research code**, not packaged CUDA extensions. They require an NVIDIA GPU, matching PyTorch/Triton, the original H3 integration and the model-specific Q/K/V capture conventions. See [reproducibility notes](docs/REPRODUCIBILITY.md) before treating them as runnable in isolation.

## HTRC variants and measured video-generation performance

**Fastest documented completed HTRC-family full run in the available source history: `flat_live`** (RTX 5070 Ti; 1344x768; **124 frames**; eight denoise steps; 50 H3 transformer blocks). The 2026-10-02 run with INT8 Q/K, `fast` mode and tuned Triton kernels recorded **24.4–25.0 s per denoise step for steps 3–7**, 26.7 s for step 8, and **386 s for the entire prompt**. These are actual ComfyUI runtime observations, **not a per-head-to-step extrapolation**. Earlier flat runs ranged 45–48 s/step before a CPU stall fix, then 33–34.5 s/step, then ~24–25 s/step after INT8 tuning.

See **[full flat HTRC results](docs/evidence/FLAT_HTRC_END_TO_END_2026-10-02.md)** and **[flat-operator semantics](docs/theory/FLAT_HTRC_OPERATOR.md)**. Original, unchanged source lives in `h3/htrc_flat.py`, `h3/htrc_flat_runner.py` and `h3/htrc_flat_triton.py`; the original profiling/sweep scripts are in `tools/`.

**This branch (`experiment/flat-tail-merge-flatq-20261111`) is not the unchanged source.** It adds: (a) the tail-in-merge variant of the flat tile/merge kernels (`tile_tail_merge`, 32 rows; ≤16 exact tail keys moved from the tile kernel to the merge kernel, removing register spills; measured 1.09–1.15× per head at 18.7k–40.8k tokens, rel-L2 ≤3e-6 vs. the unmodified kernel; inactive for leaf-32 steps); (b) `h3/htrc_flat_q.py`, a single speed/quality coefficient (`_flat_q_plan`) that maps to measured leaf/group/exact-leaf steps. The no-go evidence for the RT alternative and its unrecorded measurements are in `docs/evidence/rt_no_go_addendum/`. Quality of the coefficient steps on images and video is not established by this branch.

**Do not conflate these with hierarchical HTRC.** Its recorded early full-head, 243-frame block-0 prototype was ~170 s **for a single block**, not a finished denoise step. Later research optimized per-head streaming on saved captures but did not establish a matching full-video run for the same hierarchical implementation. The tree-free flat variant uses a different selection and value approximation; its speed and quality measurements must stay separate. The flat result is the fastest *documented full-video HTRC-family* run here, not a claim that it outperforms all other attention methods.

## 2026-11-11 — experimental batched Flat HTRC (not production)

The research branch **experiment/flat-head-batching-quant-20261111**
builds on **experiment/flat-tail-merge-flatq-20261111** and imports
arbitrary-head Flat Tile/Merge and fused K8 experiments from ComfyNodes.
The earlier APL_H3_FLAT_Q and RT evidence are preserved. See the
[migration and benchmarking manifest](docs/evidence/FLAT_BATCH_MIGRATION_2026-11-11.md).

The 56-logical-head Tile+Merge A/B was bit-exact and fast on that
stage, but the full input-to-output batched preparation was
**14.71% slower**, with higher peak allocated memory. The latest
fused K8 candidate remains **GPU UNRUN**. This branch is not
a production switch, nor native 56-distinct-head model validation.

## 2026-11-28 — Opt-in FP8-Leaf Flat HTRC (`h3/htrc_flat_fp8_leaf.py`, merged into `main`)

`h3/htrc_flat_fp8_leaf.py` introduces opt-in (`APL_HTRC_FLAT_DISPATCH=fp8_leaf`) `LEAF=64`, fused 2-pass `float8_e4m3fn` V-smoothing + zero-in-loop-dequant FP8 PV, quantized `K8/V_f8` cumulant stats (125 regs, 4 CTAs/SM on SM120), SM120 2-CTA/SM tail occupancy, normalized softmax-mass routing (`SEL_MASS`), and low-VRAM `head_group=4` dispatch (`0.69 GiB` live peak drop). Legacy defaults (`h3/htrc_flat_triton.py`, `APL_HTRC_FLAT_DISPATCH=eager|graph`) remain unchanged.

Verified RTX 5070 Ti (SM120, 16 GiB) measurements on MiniMax-H3 (56 heads, 49 blocks):
- **Real 124-frame (`1344×768`, `40,759` tokens, 6 Euler steps) HyperFlow 14B NVFP4 video:**
  - `comfy_kitchen.int8_attention` (Dense INT8): `15/15/15/16/15 s` (~76 s, 15.2 s/step).
  - `comfy_kitchen.sol_attn` (`tau=0.0`): `11/12/12/13/12 s` (~60 s, 12.0 s/step).
  - `htrc_flat_fp8_leaf` v2 (`ek=8192, legacy` selection): `12/16/13/16/14 s` (71 s, 14.2 s/step; vs Dense PSNR `20.44 dB`, SSIM `0.7376`).
  - `htrc_flat_fp8_leaf` v3 (`ek=5120, mass` selection, `hg=4`): **`10/15/11/16/11 s`** (**63 s**, 12.6 s/step; clean steps **`10–11 s/step`**, faster than `sol_attn(tau=0)`).
- **Long-context 56-head GPU scaling (`N=81,920` tokens, 49 blocks):**
  - Dense INT8: `36.1 s` | `sol_attn(tau=0)`: `23.5 s` | `htrc_flat_fp8_leaf` v3 (`g=1, ek=5120`): **`13.59 s`** (**2.66× vs Dense**, **1.73× vs Sol**) | `g=2, ek=5120`: **`11.00 s`** (**3.28× vs Dense**, **2.14× vs Sol**).
- **Real 124-frame (`1344×768`, `40,756` tokens, 5.17 s, 56 heads, 42 blocks, 8 steps, `-FirstFrame` I2V) direct A/B vs native VSA on `fastvideo_fasth3_trim_8step_nvfp4.safetensors` (RTX 5070 Ti 16 GiB):**
  - Native `vsa` (`keep=10%`, dense on steps 0–1): 8-step denoise **`124.6 s`** (`02:04`), warm steps 2–8 **`75.6 s`**, steady-state steps 4–8 **`9.29 s/step`**, VRAM reserve **`6.22 GiB`** (5 forced VRAM contractions, `~3.2 GiB` evicted/step).
  - `htrc_flat_fp8_leaf` 3D `4×4×4` (`ek=5120, hg=4, dense_steps=0`): warm steps 2–8 **`59.7 s`** (`8.46 s/step`), `2.80 GiB` reserve / 0 contractions, but sparse routing on noisy steps 0–1 (`sigma=1.0, 0.986`) caused character duplication by frame 120 (`13.14 dB / SSIM 0.3961` vs VSA).
  - **`htrc_flat_fp8_leaf` 3D `4×4×4` + `APL_HTRC_DENSE_STEPS=2` (matching VSA's 2-step dense warmup):** 8-step denoise **`113.3 s`** (`01:53`, **11.3 s faster than native VSA end-to-end**), warm steps 2–8 **`65.7 s`** (`-13%` vs VSA), steady-state **`8.62 s/step`** (**7.2% faster than native VSA**), VRAM reserve **`2.80 GiB`** (**2.2× lower than VSA**, 0 contractions/trims), zero duplication, matching scene/choreography/reset stance (`16.32 dB / SSIM 0.4862` vs VSA; frame 0 `25.43 dB / SSIM 0.8408` vs input PNG).
- **Real 260-frame (`1344×768`, `78,898` tokens, 10.83 s, 56 heads, 42 blocks, 8 steps) FastVideo FastH3 Trim (VSA-trained) video test on 16 GiB RTX 5070 Ti:**
  - Native `vsa`: **denied on block 0** (`required=12.54 GiB > free=11.61 GiB` — cannot run 260 frames on 16 GiB VRAM).
  - `htrc_flat_fp8_leaf` (1D order, `ek=5120`): `27.0 s/step` warm (`27/27/27/26/27/26/29 s`, `peak_drop=1.25 GiB`), visible 1D smear on VSA checkpoint.
  - **`htrc_flat_fp8_leaf` + fused `4×4×4` 3D-cube permutation (`APL_HTRC_FP8_TILE3D=1`, +0.04 ms / 160 KB `int32` index, zero inverse-perm pass):** **`26.6 s/step` warm** (`27/27/27/26/27/26/26 s`, `290 s` end-to-end, `peak_drop=1.31 GiB`, 0 denials) with sharply restored 2D anime outlines, character faces, samurai armor, and smooth camera push-in.
- **Runtime tuning knobs:** `APL_HTRC_FLAT_DISPATCH=fp8_leaf`, `APL_HTRC_FP8_TILE3D` (`1` default when H3 layout is supplied), `APL_HTRC_DENSE_STEPS` (ComfyNodes runtime knob: set `2` to run high-sigma steps 0–1 dense like VSA and prevent global layout drift/duplication), `APL_HTRC_FP8_EXACT_KEYS` (default `5120`; set `8192` for tighter camera/Dense trajectory parity), `APL_HTRC_FP8_SEL_MODE` (`mass` | `rel` | `legacy`), `APL_HTRC_FP8_GROUP` (`1` | `2`), `APL_HTRC_FP8_HEAD_GROUP` (default `4`; increase to `14..28` on 80–192 GiB server GPUs).

Full scaling tables, ablations, and negative results: [research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md](research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md).

## Next Step: HTRC-Aware Training / Fine-Tuning

Training-free inference optimization on Triton is now close to hardware saturation (~4.4 s attention + ~6.1 s non-attention H3 work per 124-frame step), and remaining quality trade-offs (diffuse mid-block attention on `block_24`, camera/background drift when lowering `exact_keys` to `5120`, and `group=2/4` grouping error) come from evaluating a Dense-pretrained DiT under approximate sparse routing.

**The next step is HTRC-aware fine-tuning / LoRA adaptation** (e.g., LoRA on `W_q, W_k, W_v, W_o` with Dense-teacher velocity distillation):
1. **Differentiable HTRC backward pass:** add a Triton backward kernel (or straight-through exact-leaf + differentiable far-cumulant `(G, VB, LZ)` autograd wrapper) so gradients reach `W_q` and `W_k` with $O(N)$ memory.
2. **Leaf sharpening & lower exact-key budget:** train the model to concentrate attention mass into compact `LEAF=64` blocks and adapt late temporal/camera heads (`block_49`), enabling `exact_keys=2048–4096` and `group=2` without camera or background snap-back.
3. **Long-context / server-GPU training:** leverage HTRC's near-linear scaling in the `80k–250k+` token regime to fine-tune directly on 1080p / long-duration video clips where $O(N^2)$ Dense attention is memory- and compute-prohibitive.

## What is mathematically established

For finite attention, at scaled query s define Z(s)=Σ exp(s·k), L=log Z, conditional value u=Σp·v. Then

- g=∇L=E[K];
- H=∇²L=Cov(K,K);
- J=∂u/∂s=Cov(V,K).

For node N made of children i, at the SAME query centroid, with mass weights w_i = exp(L_i)/Σ exp(L_j),

- L_N = logsumexp(L_i);
- g_N = Σ w_i g_i;
- H_N = Σ w_i [H_i+(g_i-g_N)(g_i-g_N)^T];
- u_N = Σ w_i u_i;
- J_N = Σ w_i [J_i+(u_i-u_N)(g_i-g_N)^T].

These are exact derivative identities. Approximating L_N(s0+δ) by L_N+g_N·δ+½δ^TH_Nδ, and u_N by u_N+J_Nδ, is NOT exact except at the expansion point. The mass-weighted opening certificate is a practical *heuristic*, NOT a rigorous global error bound.

See `docs/theory/` for original detailed derivations and tests.

## How to read the source

- `docs/theory/` — frozen derivations / theoretical variants. Some are historical proposed methods and were **subsequently rejected**.
- `docs/evidence/` — result files, including negative results and numeric experiment conditions.
- `h3/htrc_live.py` — the original hierarchical research state builder, using PyTorch.
- `h3/htrc_flat*.py` — the later flat (tree-free) HTRC-family operator, CUDA/Triton kernel and runner with real completed-video runtime evidence.
- `h3/rrc3_kernels.py` — B16 RRC3 and GPU/Triton kernels needed by the experimental executor.
- `h3/htrc_executor*.py` and `h3/htrc_telemetry_kernels.py` — opt-in experimental GPU executor and helpers, **not an end-to-end Sol replacement**.
- `tools/` — preserved experiment-specific checks/replay scripts, including flat HTRC runtime kernel sweeps and profiling. They may require saved H3 tensors or modules absent from this clean export.

**Important limitation:** The archived GPU source requires NVIDIA CUDA, PyTorch, Triton and the original H3 runtime shapes/protocol. Flat HTRC was measured inside ComfyUI, but **this standalone repository has not independently reproduced those GPU numbers**. The NumPy tests exercise the mathematical reference only; they do not validate either CUDA backend or end-to-end video generation.

## Findings and important negative results

The 2026-09-25 held-out even/odd-query offline tree experiment (eight representative heads) recorded at open=0.02: mean abs log-Z error ~0.01638, total source-work reduction ~18.99x. **This is not a 19x GPU speedup.** A later 243-frame block-0 live canary (56 heads) needed ~109 seconds for state build and ~58 seconds for traversal, ~170 seconds total; runtime optimization is unresolved.

Signed rank-8 curvature as the *primary accepted-node mass Hessian* was rejected: it kept routing decisions but substantially worsened log-mass error. The latest accepted research authority is second-order log-mass, first-order value dipole, mass-only routing, and cross-fit query-centroids (Cq=32/K=16). The runtime prototype's rank-8/monopole value mode is a narrower, non-equivalent implementation gate.

## Source provenance

- Mathematical source: `ASarych/ComfyNodes`, branch `research/h3-math-probe`, tip `542a0d3e68aff62cfd910a967b2e7cf3ac760d46`.
- Runtime / historical result source: branch `feature/apl-h3-runtime`, tip `79c5d494adc26a2410422f79a49355996e1948af`.
- **Fastest recorded completed HTRC-family video:** branch `research/h3-flat-live`, tip `571a7a3e6cbc7c76112ca21ea5d4f2a21a3d649f`, measured 2026-10-02; the flat source Git blobs are preserved verbatim.
- Original blobs are copied byte-for-byte by Git object SHA; README and supplementary proof / publication guides are new.

## Publication history and licensing

This public repository contains **files-only copies** of the selected original research blobs and **does not inherit the private ComfyNodes Git history**. Historical origin commits are listed for provenance; some original source links point to a private repository and are not publicly readable. Runtime timings are reported observations from its saved research state, not new independent benchmark runs.

The repository includes the [MIT license](LICENSE) created by its owner. Original experimental modules were copied from the author's own project; check any third-party notices and dependencies before redistribution of derivative integrations.

A standalone NumPy mathematical reference is now included in `src/htrc_reference/`, with 5 deterministic tests in `tests/` and a demo in `examples/`. Run `python -m pip install -e .`, then `python -m unittest discover -s tests -v` and `python examples/demo.py`. The reference illustrates exact tree identities with ordinary softmax leaves; unlike the H3 code it does not implement B16 antipodal RRC3 leaves or Triton traversal.

