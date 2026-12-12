# H3 Flat: KV64plus (research, opt-in)

This package contains the exact-math attention changes evaluated on FastH3 Trim NVFP4, not an MLP change or a new default. It slices contiguous K/V heads rather than gathering them, processes 64 query centers per full window, changes the full-window statistics tile from 16 centers × 4 leaves to 32 × 1, and writes the tail-merged result directly into the BF16 output. It does not approximate additional tokens, alter the merge summation order, or reuse values across denoise steps. The compact-tail follow-up is not included.

## Measured result

RTX 5070 Ti 16 GiB, 864 × 480, 243 frames, seed 424243, one fixed image-to-video input, res_multistep/simple. Two initial Dense INT8 steps, six Flat steps, `view_copy` on both sides. These are whole model runs **to saved latents**, not MP4 render times.

| Profile | Before denoise | First Dense step | Six Flat steps | Request to saved latent |
|---|---:|---:|---:|---:|
| Prior `view_copy` reference | 12.86 s | 10.39 s | 81.03 s | 114.90 s |
| `kv64plus`, cold | 79.44 s | 55.27 s | 65.94 s | 211.31 s |
| `kv64plus`, files warmed | 15.53 s | 10.55 s | 64.40 s | **101.17 s** |

Both candidate runs completed all 336 attention calls (84 Dense, 252 Flat) and matched both the reference video and audio latents bit-for-bit. The warmed candidate cut the six Flat steps by 20.5% and request-to-latent by 12.0% versus the earlier reference. The latter is a descriptive comparison against a separate historical run, not an interleaved benchmark or an estimate of the incremental `plus` gain over `kv64`. File warm-up took 16.02 s before launch; it is excluded from the request timer. Two settings changed together (Chrome closed and files warmed), so these runs do not identify a browser-only or RAM-only effect. No new clip or quality evaluation and no claim for other shapes or cards.

## Source and usage

The experimental hook expects the source layout of the [pinned Flat H3 runtime](https://github.com/ASarych/HTRC/tree/b01a79c2c824e253b4b19d52a72c342dd572740b/h3). The run used a local ComfyNodes installation based on `7e2559212c59f79cffe5740e0fa35d82afacf6c3` with local changes; this directory is not a full redistribution of that installation. The hook edits trusted loaded source in the current process only. It fails on unsupported shapes or changed source anchors instead of selecting a different implementation silently.

1. Use the pinned runtime with an existing H3 host integration. Add this directory to the Python import path. Once the host loads the native Flat module, pass that module to `live_hook.install(runtime)` before sampling. Keep the hook disabled for the baseline.
2. In the candidate use `APL_HTRC_DENSE_STEPS=2`, `APL_HTRC_FLAT_QUERY_STAGING=view_copy`, `APL_HTRC_FLAT_TILES=64`, `APL_HTRC_FLAT_MODE=fast`, `APL_HTRC_FLAT_KV_STAGING=gather`, and enable the Flat workspace. The experimental contiguous slice is inside the hook; the staging configuration remains `gather`. For the reference keep the existing 16-center window and `view_copy`.
3. Use the same permitted input, prompt, seed, checkpoint, and sampler for both runs. Confirm actual Dense/Flat dispatch and save both latent tensors. For a comparison in the original report format, `check_latents.py BASELINE_RUN CANDIDATE_RUN` takes directories containing `routes.csv` (columns step, block, attention, function, query_staging, tiles), `latents/denoised.safetensors`, and the candidate's `hits.txt` (contiguous-slice invocations). The host must collect these, or compare the tensors independently. No input media, prompts, model weights, raw logs or latent files are distributed.

See [machine-readable timings](results.json).
