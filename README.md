# hunyuanvideo-1.5-mlx

An MLX port of HunyuanVideo 1.5 at 480p for Apple Silicon. It covers text-to-video and image-to-video,
including the CFG-distilled and step-distilled checkpoints. Everything runs natively in MLX: the 8.3B
transformer, the Qwen2.5-VL text encoder, the Glyph-ByT5 encoder, the SigLIP image encoder and the 3D VAE
with tiled decode. It needs no PyTorch, CUDA or MPS.

## Model licence

**This repository contains code only. It does not include or redistribute any model weights, and it grants
no rights to the model.**

- The HunyuanVideo 1.5 weights belong to Tencent and are licensed under the
  [Tencent Hunyuan Community License Agreement](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE).
- You download the weights yourself and must read and accept that licence yourself before you use them.
  `download.sh` shows this notice and asks you to confirm before it downloads anything.
- That licence does not apply in the European Union, the United Kingdom or South Korea.
- This repository ships no sample outputs.

`download.sh` fetches the diffusers-format copies of the weights published on Hugging Face by
[hunyuanvideo-community](https://huggingface.co/hunyuanvideo-community), pinned by commit. Tencent's own
release is at [tencent/HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5).

The code in this repository is licensed under Apache-2.0 (see `LICENSE` and `NOTICE`).

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./download.sh ~/models/HunyuanVideo-1.5        # shared parts ~19 GB, plus ~31 GB / ~16 GB per transformer
export HY15_MODELS=~/models/HunyuanVideo-1.5

# text to video: 848x480, 121 frames (5 s at 24 fps)
python generate.py --variant 480p_t2v_distilled --prompt "A steaming cup of coffee beside a rainy window" \
    --seed 42 --out out/t2v.mp4

# image to video: the start frame is resized and cropped to the nearest 480p bucket
python generate.py --variant 480p_i2v_step_distilled --image start.png --prompt "..." --out out/i2v.mp4
```

`--models-dir <dir>` overrides `HY15_MODELS`. Run `python generate.py --help` for every flag. Each run writes
`<out>.mp4`, `<out>.json` (settings and per-stage measurements) and `<out>.latents.npy`.

The first run of each variant converts its fp32 transformer to a bf16 MLX copy next to it
(`<variant>/transformer-mlx-bf16/`, 16.6 GB). Later runs load that copy.

| Variant | Defaults | Passes per step |
|---|---|---|
| `480p_t2v`, `480p_i2v` | guidance 6, shift 5, 50 steps | 2 |
| `480p_t2v_distilled`, `480p_i2v_distilled` (CFG-distilled) | guidance 1, shift 5, 50 steps | 1 |
| `480p_i2v_step_distilled` | guidance 1, shift 7, 12 steps | 1 |

The defaults match the scheduler and guider configs shipped with the checkpoints. There is no step-distilled
text-to-video checkpoint at 480p.

## Benchmarks

Both runs were on one Mac Studio M2 Max (38-core GPU, 96 GB) at 480p and 121 frames, in bf16 with VAE tiling on.

| Run | Size | Steps | s/step | Wall time | MLX peak | GPU energy |
|---|---|---:|---:|---:|---:|---:|
| Image to video, `480p_i2v_step_distilled` | 832x480 | 12 | 188 | 43.5 min | 32.9 GB | 121 kJ |
| Text to video, `480p_t2v_distilled` | 848x480 | 50 | 182 | 157.6 min | 32.9 GB | 455 kJ |

The VAE decode sets the memory peak, not the transformer: the transformer peaks at 20.8 GB and the
decode at 32.9 GB. Machines with less memory than this have not been tested. Attention over the full
~49,000-token sequence dominates the time per step, at about 6.9 TFLOP/s sustained.

GPU energy is recorded only if `HY15_ENERGY_CMD` names a command that prints JSON with a cumulative
`"GPU Energy"` value in joules. Without it, the energy fields are left out.

## Parity

Every component was checked against the PyTorch reference (diffusers and transformers at the pinned
commits), running fp32 on CPU:

- **Tiny random-weight configs** (`tests/test_parity.py`): every component is within 2e-5 relative.
- **Real weights in fp32:** within 7e-5 relative.
- **Real weights in bf16:** the transformer, Qwen and the VAE stay at cosine ≥ 0.99994. SigLIP drifted to
  cosine 0.988 in bf16, so it runs in fp32.
- **End to end against the diffusers pipeline at a tiny size, with the same starting noise:** the latents
  agree to cosine 0.99986 for text-to-video and 0.9995 for image-to-video.

The real-weight and end-to-end harnesses are not in this repository.

```bash
pip install -r requirements-test.txt
python tests/test_parity.py      # no weights needed; the prompt-template check runs only if HY15_MODELS is set
```

## What differs from the CUDA implementation

1. **Padding tokens are dropped, not masked.** The reference pads the text streams and masks them. Valid
   tokens never attend to padding, so running only the valid tokens gives the same result, and it lets MLX
   use its fused attention kernel.
2. **Classifier-free guidance runs as two batch-1 passes,** because the two prompts have different valid
   lengths once padding is gone.
3. **Only 26 of Qwen's 28 layers run.** The model reads `hidden_states[-3]`, so layers 27 and 28, the final
   norm and the LM head are never loaded.
4. **VAE convolutions run in frame chunks with a 2-frame halo.** The output is the same and memory stays
   bounded. Spatial tiling follows the reference: 256 px tiles, 25% overlap and the same blending.
5. **Channels-last throughout,** including the VAE's pixel-shuffle rearranges.
6. **Latents and timesteps stay in float32 between steps.**
7. **One process, stage by stage:** each model is freed before the next loads.
8. **Not ported:** 720p/1080p super-resolution, prompt rewriting, sparse attention, FP8, SageAttention and
   step caching.

The same seed does not give the same video as a CUDA run, because the starting noise comes from MLX's random
number generator. To replay a given start, pass its noise as an `.npy` through `Settings.noise` in
`hy15mlx/pipeline.py`.

## Known issue: macOS GPU watchdog

A 5-second 480p clip is a ~48,000-token sequence, and each denoising step keeps the GPU busy for about three
minutes. If the Mac is also drawing a busy screen, macOS can stop the run with
`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`. In our runs this happened at random steps, never at
the same point twice, and the same command finished when the screen was idle. Run long clips unattended or
with the display asleep.

## Layout

| Path | What |
|---|---|
| `hy15mlx/dit.py` | the transformer: 54 dual-stream blocks, token refiner, 3D RoPE |
| `hy15mlx/encoders.py` | the Qwen2.5-VL text model, the Glyph-ByT5 (T5) encoder and the SigLIP vision encoder |
| `hy15mlx/vae.py` | the 3D causal VAE: encoder, decoder and tiled decode |
| `hy15mlx/pipeline.py` | prompt template, resolution buckets, flow-matching sampler, video writing |
| `hy15mlx/loading.py` | loads the diffusers-format safetensors into MLX (key names kept, layouts converted) |
| `hy15mlx/measure.py` | per-stage wall time, memory peak, swap and optional GPU energy |
| `generate.py` | the CLI |
| `download.sh` | weight download at pinned revisions, behind the licence notice |
| `tests/test_parity.py` | CPU parity against diffusers/transformers with tiny random weights |
