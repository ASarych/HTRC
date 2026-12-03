# HTRC-Aware Fine-Tuning Design Doc (VSA Checkpoint → HTRC `FP8-Leaf64` 3D)

**Status:** Proposed Design / Technical Specification (RFC)  
**Date:** 2026-12-03  
**Base Runtime Authority:** `h3/htrc_flat_fp8_leaf.py` (`main`, commit `07e6f48`)  
**Target Base Checkpoint:** BF16 upstream VSA-trained MiniMax-H3 checkpoint (e.g., `FastVideo FastH3 Trim` 8-step master weights; **never** train directly on NVFP4 inference weights)

---

## 1. Executive Summary & Technical Specification (ТЗ)

### Why adapt a VSA checkpoint instead of a Dense checkpoint?
Empirical RTX 5070 Ti (16 GiB) measurements in `research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md` established that a VSA-trained MiniMax-H3 checkpoint (`FastH3 Trim`) is already structurally aligned with `4×4×4 = 64`-token spatiotemporal cubes (`APL_HTRC_FP8_TILE3D=1`):

- Zero-shot (`no fine-tuning`), `HTRC 3D 4×4×4` + `APL_HTRC_DENSE_STEPS=2` (`ek=5120, hg=4`) already runs **11.3 s faster end-to-end than native VSA** on 124-frame I2V (`113.3 s` vs `124.6 s`; `8.62` vs `9.29 s/step`) at **2.2× lower VRAM reserve** (`2.80` vs `6.22 GiB`, 0 evictions) and runs 260-frame (`78.9k`-token) video where native VSA fails block-0 VRAM admission (`12.54 > 11.61 GiB`).
- Because VSA already trained the model's attention heads to concentrate probability mass inside `4×4×4` cubes, adapting it to HTRC requires **far fewer steps and far less data** than adapting a Dense checkpoint from scratch.

### Concrete Goal & Exit Criteria
Close the remaining visual gap (slight fine-contour softness during rapid body contact on frames 60–90) **and** safely push sparsity/speed past the training-free ceiling:

| Metric | Current Zero-Shot (`FastH3 Trim` + HTRC 3D) | Target After Fine-Tuning | Stretch Target |
| :--- | :---: | :---: | :---: |
| **`exact_keys` (`TILE3D=1`)** | `5120` (80 leaves, 12.5% @ 40.8k) | **`3072`** (48 leaves, 7.5% @ 40.8k) | **`2048`** (32 leaves, 5.0% @ 40.8k) |
| **Query center grouping (`group`)** | `1` | `1` | **`2`** |
| **Dense warmup steps (`APL_HTRC_DENSE_STEPS`)** | `2` (steps 0–1) | **`1`** (or `2`) | **`0`** (all 8 steps HTRC) |
| **124-frame (`40.8k`) step time (RTX 5070 Ti)** | `8.62 s/step` | **`<= 7.8 s/step`** | **`<= 7.0 s/step`** |
| **260-frame (`78.9k`) step time (RTX 5070 Ti)** | `26.6 s/step` | **`<= 20.0 s/step`** | **`<= 17.5 s/step`** |
| **Held-out quality vs native VSA (124f I2V & T2V)** | `16.32 dB / SSIM 0.4862` (slight rapid-contact softness) | **`>= 20.0 dB / SSIM >= 0.72`**, crisp fast contact, 0 entity duplication, 0 camera snap-back | Blind human A/B parity or win vs native VSA |
| **NVFP4 post-training export parity** | — | Max `< 0.5 dB` PSNR drop vs BF16 adapted checkpoint | Lossless runtime LoRA merge over NVFP4 |

---

## 2. Standard ML Lab Workflow (How Labs Actually Run This)

In production video labs (FastVideo, Lightricks, Wan, Runway), sparse-attention adaptation is **not** a single monolithic training script. It is executed as five strict artifacts with explicit kill gates:

```mermaid
flowchart TD
    A["1. Design Doc & Exit Criteria (ТЗ)"] --> B["2. Differentiable Backward + Gradcheck Gate"]
    B --> C["3. Offline Latent + Conditioning Cache (1k–5k Clips)"]
    C --> D["4. Staged Curriculum (Stage 0 Canary -> Stage 1 Align -> Stage 2 Anneal -> Stage 3 Long-Ctx)"]
    D --> E["5. Frozen Eval Harness + NVFP4 Export & Live 16 GiB Gate"]
```

No stage begins until the previous stage's automated gate passes.

---

## 3. Prerequisite Engineering: Differentiable HTRC Backward Pass

Currently, `h3/htrc_flat_fp8_leaf.py` is inference-only (`@torch.no_grad()`). Training requires gradients $\partial \mathcal{L} / \partial Q, \partial \mathcal{L} / \partial K, \partial \mathcal{L} / \partial V$ flowing back into attention projections.

### Mathematical Structure (Why HTRC Has a Cleaner Backward Than Hard-Mask VSA)
In HTRC, each query row $r$ inside tile $t$ combines:
- **Near-field exact leaves** $l \in \mathcal{S}_t$ (`top-k` indices from `SEL_MASS`): exact softmax attention over the 64 tokens inside each selected `4×4×4` cube.
- **Far-field cumulants** $l \notin \mathcal{S}_t$: smooth summary states $(L_l, G_l, VB_l)$ computed as softmax-weighted averages of $(K_j, V_j)$ around the tile query center $\mu_t$.

During backward:
1. **Discrete `topk` indices $\mathcal{S}_t$:** stop-gradient through index selection (standard straight-through practice used in VSA / NSA / MoBA).
2. **Near-field leaves:** standard FlashAttention-style tiled recomputation over $(Q_t, K_{\mathcal{S}_t}, V_{\mathcal{S}_t})$ producing exact $(\mathrm{d}Q_{\text{near}}, \mathrm{d}K_{\text{near}}, \mathrm{d}V_{\text{near}})$ scattered back via `inv_perm`.
3. **Far-field cumulants:** unlike hard-masked VSA (where unselected tokens receive **zero** gradient), HTRC's far-field terms $(L_l, G_l, VB_l)$ are smooth differentiable functions of $(K_j, V_j)$ and $\mu_t$. Backpropagating through `(G, VB, LZ)` sends **non-zero gradient signal to every token in the sequence**, teaching the model both *what* to focus into near cubes and *how* to make far cubes smoother for linear cumulant collapse.

### Two-Phase Backward Implementation
- **Phase A (Fastest to validate — PyTorch / Flash-recompute Autograd Wrapper, BF16):**
  - Wrap exact-near + differentiable far-cumulant forward/backward in a `torch.autograd.Function` with tile-level recomputation (no $O(N^2)$ stored attention matrix).
  - Sufficient for `N <= 40.8k` with gradient checkpointing on 80–141 GiB GPUs.
- **Phase B (Long-Context Production — Triton Backward Kernel):**
  - Fuse near-leaf and far-cumulant backward passes into Triton kernels for $O(N)$ activation memory at `80k–160k` tokens.
- **Mandatory Gate (Stage 0a):** `torch.autograd.gradcheck` / finite-difference cosine parity `>= 0.995` in FP32/BF16 on synthetic `N = 512, 1029` (testing both aligned and `HAS_TAIL=1`) with `TILE3D=1`.

---

## 4. Adapter Parameterization & Loss Function

### Trainable Parameters (LoRA + QK-Norm)
Full-parameter fine-tuning of a 14B video DiT risks catastrophic forgetting of motion/aesthetics and requires >110 GiB for optimizer states alone. Standard lab practice for sparse-attention adaptation is targeted adaptation:
- **LoRA (`rank = 32` or `64`, `alpha = rank`, dropout `0.0`)** on `W_q, W_k, W_v, W_o` across all 42 transformer blocks.
- **Optionally unfreeze `q_norm` and `k_norm` scales** (negligible parameter count, directly controls attention logit sharpness and leaf concentration).
- **Freeze MLP, modulation, patchify, final layer, and audio-specific branches** (visual-media focus; if training on AV latents, run audio forward frozen for teacher parity without updating audio weights).
- **Total trainable parameters:** `~60M–120M` (~0.5–0.9% of 14B).

### Composite Loss (Critical Detail for 8-Step Distilled Checkpoints!)
`FastH3 Trim` is **already an 8-step few-step distilled model** (`shift_video=10.0, shift_audio=3.0`, `res_multistep / simple`). Training it with a naive uniform-$t$ diffusion loss will break its 8-step trajectory!

Therefore, timesteps MUST be sampled from the **exact 8-step shifted inference sigma grid** $\{\sigma_0, \dots, \sigma_7\}$ (with emphasis on sparse steps $\sigma_2 \dots \sigma_7$, plus optional $\sigma_0, \sigma_1$ if targeting `dense_steps < 2`):

$$\mathcal{L} = \mathcal{L}_{\text{vel}} + \lambda_{\text{attn}} \mathcal{L}_{\text{attn}} + \lambda_{\text{fm}} \mathcal{L}_{\text{fm}}$$

1. **Primary — Self-Distillation Velocity Loss ($\lambda = 1.0$):**
   $$\mathcal{L}_{\text{vel}} = \mathbb{E}_{\sigma_i, x_0, \epsilon}\left[\left\| v_\theta^{\text{HTRC}}(x_{\sigma_i}, \sigma_i, c) - v_{\text{teacher}}^{\text{VSA}}(x_{\sigma_i}, \sigma_i, c) \right\|_2^2\right]$$
   *Zero extra VRAM trick:* because the base weights are frozen, the **exact same single 14B BF16 model** serves as both teacher and student — run one `torch.no_grad()` pass with LoRA disabled and native VSA (or Dense) enabled to get $v_{\text{teacher}}$, then run the student pass with LoRA + HTRC enabled!
2. **Secondary — Intermediate Attention-Output Matching ($\lambda_{\text{attn}} = 0.2 \to 0.0$ in Stage 2):**
   $$\mathcal{L}_{\text{attn}} = \frac{1}{|B|} \sum_{b \in \{0, 10, 21, 31, 41\}} \left\| \text{Attn}_b^{\text{HTRC}} - \text{Attn}_b^{\text{teacher}} \right\|_2^2$$
   Directly targets diffuse middle blocks and late temporal/camera blocks (`block_24` / `block_41`), accelerating convergence 3–5× in the first 300 steps.
3. **Tertiary — Clean Flow-Matching Anchor ($\lambda_{\text{fm}} = 0.05\text{–}0.10$):**
   Prevents teacher-artifact amplification when distilling on high-motion ground-truth video latents.

---

## 5. Dataset & Offline Caching Strategy

Adapting an already-trained 14B video model from VSA to HTRC does **not** require millions of clips. In practice, **1,000–3,000 curated high-motion clips** (even **500–1,000 clips** for a focused LoRA MVP) are sufficient — quality and motion diversity matter far more than raw volume.

### Curated Mix (Target: 1,500–3,000 clips, 5–12 s each, 24 fps)
- **40% High-motion / rapid contact / camera orbits:** martial arts, sports, dynamic camera push-in/orbit (directly fixes the rapid-contact softness seen on frames 60–90).
- **30% Stylized 2D animation / crisp inked outlines:** tests fine high-frequency edge retention under `FP8 PV` and `LEAF=64`.
- **30% Photorealistic multi-subject scenes & faces:** enforces identity consistency and prevents entity duplication.
- **Conditioning split:** **50% I2V (`first_frame` conditioned)** + **50% T2V** so both modes stay sharp.

### Offline Pre-Processing Pipeline (Run Once Before GPU Training)
1. **Filtering:** Reject any clip with shot cuts (PySceneDetect), heavy compression artifacts, static slideshows (low optical flow), or resolution `< 768p`.
2. **H3 Frame-Grid Bucketing (`length = 17k + 5`):**
   - **Bucket A (Warmup):** `832×480` or `960×544`, `56–90` frames (`~10k–18k` tokens).
   - **Bucket B (Primary):** `1344×768`, `124` frames (`40,756` tokens).
   - **Bucket C (Long-Context):** `1344×768`, `260` frames (`78,898` tokens).
3. **Offline Latent + Text/Image Conditioning Cache:**
   - Pre-encode every clip with `minimax_h3_video_vae_fp16` and `p-h3-image_text_encoder` into `.safetensors` shards (`video_latent`, `first_frame_latent`, `text_embeds`, `layout_meta`).
   - During training, **neither VAE nor text encoder is loaded into GPU VRAM**.
4. **Frozen Held-Out Evaluation Set (NEVER in Train):**
   - **50 fixed prompts** (25 I2V + 25 T2V), explicitly including the canonical 124-frame `bear_fight` I2V and 260-frame T2V tests from `research/H3_FLAT_LEAF64_FP8_PV_SCALING_2026-11-28.md`.

---

## 6. Staged Curriculum & Kill Criteria

| Stage | Goal & Config | Data & Steps | Pass / Kill Gate |
| :--- | :--- | :--- | :--- |
| **Stage 0: Sanity & Canary** | Gradcheck (`N=512, 1029`) + overfit 4 cached 124f clips (`ek=5120, BF16`) | 4 clips, 50 steps (`lr=1e-4`, AdamW) | **Kill if:** gradcheck `< 0.995`, any NaN/Inf, or overfit loss fails to drop >80%. |
| **Stage 1: Alignment Warmup** | Match VSA quality at `ek=5120, TILE3D=1, g=1`, `L_vel + 0.2 L_attn` | Bucket A (150 steps) + Bucket B (350 steps), eff. batch 8–16, cosine LR `1e-4 -> 2e-5` | **Pass if:** held-out 124f I2V PSNR `>= 19.5 dB` vs VSA, rapid-contact softness gone. |
| **Stage 2: Sparsity Annealing + QAT** | Anneal `ek: 5120 -> 3072 -> 2048` + enable INT8-K / FP8-V fake-quant (QAT) in forward; test `g=2` and `dense_steps=1` | Bucket B, 600–1,000 steps, LR `3e-5 -> 5e-6`, `L_vel + 0.05 L_fm` | **Pass if:** `ek=3072` matches Stage 1 visual sharpness on 50-clip eval with 0 duplication / 0 drift. |
| **Stage 3: Long-Context Polish & Export** | Generalize to 260f (`78.9k` tokens) + merge/export NVFP4 + live 16 GiB benchmark | Bucket C (100–200 steps, sequence parallel), then live RTX 5070 Ti 16 GiB test | **Pass if:** 124f `<= 7.8 s/step`, 260f `<= 20 s/step`, 0 VRAM denials, NVFP4 parity `< 0.5 dB` vs BF16. |

### Key Lab Hygiene Rules
- **Always evaluate via real 8-step generation + decoded video**, not just single-step validation loss (a low single-step MSE can still hide multi-step drift).
- **Enable QAT in Stage 2** (`K8` per-leaf INT8 + `V_f8` per-channel FP8 fake-quant): otherwise BF16 LoRA can drift slightly when deployed onto `htrc_flat_fp8_leaf.py`.
- **Keep NVFP4 export as a separate audited gate:** merge LoRA into BF16 master weights → re-pack NVFP4 (or validate runtime LoRA over NVFP4) and compare BF16 vs NVFP4 side-by-side on the exact same seed.

---

## 7. Realistic Hardware, Memory & Cloud Budget Estimate

A single 16 GiB consumer GPU cannot hold a 14B BF16 base model + activations for 40k–80k token backpropagation (28 GiB weights + ~2 GiB LoRA/AdamW + ~18–25 GiB checkpointed activations ≈ **48–55 GiB** at 40.8k tokens).

However, because this is **LoRA distillation on a VSA-pretrained checkpoint** (not pretraining from scratch), the actual cloud compute budget is surprisingly modest:

| Stage | Recommended Cloud GPU | Wall Time | Approx. Cloud Cost (On-Demand H100/H200) |
| :--- | :--- | :---: | :---: |
| **Offline Latent/Conditioning Caching (2k clips)** | 1× RTX 5070 Ti (local) or 1× L40S/A100 | 3–6 hrs | \$0 (local) – \$10 |
| **Stage 0 (Gradcheck + 4-clip overfit canary)** | 1× H100 80 GiB (or 1× H200 141 GiB) | 2–4 hrs | \$10–\$16 |
| **Stage 1 + Stage 2 (1,000–1,500 steps, Bucket A/B)** | 4× H100 80 GiB (DDP, zero duplicate teacher via LoRA toggle) | 12–24 hrs | **\$150–\$350** |
| **Stage 3 (200 steps @ 78.9k tokens, Ulysses SP)** | 4× H100 80 GiB or 2× H200 141 GiB | 4–6 hrs | \$60–\$120 |
| **Total MVP Adaptation Sprint** | — | **~1–2 days** | **~\$220–\$500** |

---

## 8. Immediate Implementation Checklist (Before Renting Any Training GPU)

1. Implement `h3/htrc_flat_autograd.py` (Phase A differentiable near-exact + far-cumulant backward wrapper with `TILE3D=1` and `HAS_TAIL=1`).
2. Add CPU/GPU `gradcheck` contract test in `tools/test_htrc_flat_autograd.py` (runnable locally on RTX 5070 Ti at `N = 512..2048`).
3. Build offline latent-caching script using the existing H3 VAE + P-H3 encoder and cache the 50-clip frozen eval set locally.
4. Rent 1× H100 for Stage 0 canary; scale to 4× H100 only after Stage 0 passes cleanly.
