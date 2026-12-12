"""Component parity, MLX port vs the PyTorch reference (diffusers / transformers at the pinned commits).

CPU only, tiny random-weight configs, float32 on both sides: this checks the *math and layout* of every
component. No model weights are needed. Needs `pip install -r requirements-test.txt` (PyTorch on CPU, diffusers).
The prompt-template check also needs the Qwen tokenizer from download.sh (HY15_MODELS); it is skipped without it.
Each check prints max|diff| and max|diff|/max|ref| and fails above 1e-4 relative.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

mx.set_default_device(mx.cpu)
torch.manual_seed(0)
torch.set_grad_enabled(False)
RESULTS = {}
TOL = 1e-4


def cmp(name, ref, got, tol=TOL):
    ref = ref.detach().float().numpy() if isinstance(ref, torch.Tensor) else np.asarray(ref, dtype=np.float32)
    got = np.array(got.astype(mx.float32)) if isinstance(got, mx.array) else np.asarray(got, dtype=np.float32)
    assert ref.shape == got.shape, f"{name}: shape {ref.shape} vs {got.shape}"
    d = float(np.max(np.abs(ref - got)))
    rel = d / max(float(np.max(np.abs(ref))), 1e-12)
    ok = rel < tol and np.isfinite(got).all()
    RESULTS[name] = {"max_abs": d, "rel": rel, "ok": bool(ok), "shape": list(ref.shape)}
    print(f"  {'PASS' if ok else 'FAIL'} {name:42s} max|d| {d:.3e}  rel {rel:.3e}  {list(ref.shape)}")
    return ok


def to_mx(sd, transform=None):
    out = {}
    for k, v in sd.items():
        a = mx.array(v.detach().float().numpy())
        out[k] = transform(k, a) if transform else a
    return out


def load_into(model, weights):
    from hy15mlx.loading import _apply
    return _apply(model, weights, mx.float32)


def randomize(module, scale=0.2):
    for p in module.parameters():
        p.copy_(torch.randn_like(p) * scale)
    return module


# ------------------------------------------------------------------------------------------------ DiT

def test_dit():
    print("DiT")
    from diffusers import HunyuanVideo15Transformer3DModel
    from hy15mlx.dit import DiTConfig, HunyuanVideo15Transformer
    for meanflow in (False, True):
        cfg = dict(in_channels=65, out_channels=32, num_attention_heads=2, attention_head_dim=32, num_layers=2,
                   num_refiner_layers=1, mlp_ratio=4.0, text_embed_dim=48, text_embed_2_dim=40,
                   image_embed_dim=24, rope_theta=256.0, rope_axes_dim=(8, 12, 12), use_meanflow=meanflow)
        ref = randomize(HunyuanVideo15Transformer3DModel(**cfg).eval())
        mine = HunyuanVideo15Transformer(DiTConfig.from_dict(cfg))

        def tf(k, a):
            return a.reshape(a.shape[:2]) if k == "x_embedder.proj.weight" else a
        load_into(mine, to_mx(ref.state_dict(), tf))
        T, H, W = 3, 4, 5
        x = torch.randn(1, 65, T, H, W)
        text = torch.randn(1, 10, 48)
        tmask = torch.tensor([[1] * 7 + [0] * 3])
        byt5 = torch.randn(1, 6, 40)
        bmask = torch.tensor([[1] * 4 + [0] * 2])
        t = torch.tensor([873.5])
        t_r = torch.tensor([640.25]) if meanflow else None
        for mode in ("t2v", "i2v", "t2v_nobyt5"):
            img = torch.zeros(1, 9, 24) if mode.startswith("t2v") else torch.randn(1, 9, 24)
            bm = torch.zeros_like(bmask) if mode == "t2v_nobyt5" else bmask
            r = ref(hidden_states=x, timestep=t, encoder_hidden_states=text, encoder_attention_mask=tmask,
                    timestep_r=t_r, encoder_hidden_states_2=byt5, encoder_attention_mask_2=bm,
                    image_embeds=img, return_dict=False)[0]
            xm = mx.array(x.permute(0, 2, 3, 4, 1).numpy())
            g = mine(xm, mx.array(t.numpy()), mx.array(text[:, :7].numpy()),
                     None if mode == "t2v_nobyt5" else mx.array(byt5[:, :4].numpy()),
                     None if mode.startswith("t2v") else mx.array(img.numpy()),
                     t_r=None if t_r is None else mx.array(t_r.numpy()))
            cmp(f"dit[{mode}{',meanflow' if meanflow else ''}]", r.permute(0, 2, 3, 4, 1), g)


# ------------------------------------------------------------------------------------------------ VAE

def test_vae():
    print("VAE")
    from diffusers import AutoencoderKLHunyuanVideo15
    from hy15mlx.vae import AutoencoderKLHunyuanVideo15 as Mine, VAEConfig
    cfg = dict(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 16, 32, 64, 64),
               layers_per_block=2, spatial_compression_ratio=16, temporal_compression_ratio=4)
    ref = AutoencoderKLHunyuanVideo15(**cfg).eval()
    randomize(ref, 0.15)
    mine = Mine(VAEConfig.from_dict(cfg))

    def tf(k, a):
        return a.transpose(0, 2, 3, 4, 1) if (k.endswith(".weight") and a.ndim == 5) else a
    load_into(mine, to_mx(ref.state_dict(), tf))
    cl = lambda a: mx.array(a.permute(0, 2, 3, 4, 1).numpy())  # noqa: E731
    back = lambda a: a.permute(0, 2, 3, 4, 1)  # noqa: E731

    x = torch.randn(1, 3, 9, 64, 64)
    cmp("vae.encoder(9x64x64)", back(ref.encoder(x)), mine.encoder(cl(x)))
    x1 = torch.randn(1, 3, 1, 64, 96)
    m_ref = ref.encode(x1).latent_dist.mode()
    cmp("vae.encode_mean(1 frame, i2v path)", back(m_ref), mine.encode_mean(cl(x1)))
    z = torch.randn(1, 4, 3, 6, 7)
    cmp("vae.decoder(3x6x7)", back(ref.decoder(z)), mine.decoder(cl(z)))
    ref.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64, tile_latent_min_height=4,
                      tile_latent_min_width=4)
    mine.tile_sample, mine.tile_latent = 64, 4
    cmp("vae.tiled_decode(3x6x7, 4-latent tiles)", back(ref.decode(z).sample), mine.decode(cl(z), tiled=True))


# ------------------------------------------------------------------------------------------------ Qwen

def test_qwen():
    print("Qwen2.5-VL text model")
    from transformers import Qwen2_5_VLTextConfig, Qwen2_5_VLTextModel
    from hy15mlx.encoders import QwenConfig, QwenTextEncoder
    hc = Qwen2_5_VLTextConfig(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                              num_hidden_layers=5, vocab_size=300, rms_norm_eps=1e-6, rope_theta=1_000_000.0,
                              max_position_embeddings=512,
                              rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3], "rope_type": "default"})
    ref = randomize(Qwen2_5_VLTextModel(hc).eval(), 0.1)
    mine = QwenTextEncoder(QwenConfig(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                      num_key_value_heads=2, num_hidden_layers=5, vocab_size=300), skip=2)
    w = {k: v for k, v in to_mx(ref.state_dict()).items()
         if k == "embed_tokens.weight" or (k.startswith("layers.") and int(k.split(".")[1]) < 3)}
    load_into(mine, w)
    ids = torch.randint(0, 300, (1, 16))
    mask = torch.tensor([[1] * 12 + [0] * 4])  # right padding, as the reference tokenizer does
    r = ref(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-3][:, :12]
    g = mine(mx.array(ids[:, :12].numpy()))
    cmp("qwen hidden_states[-3] (valid tokens)", r, g)


# ------------------------------------------------------------------------------------------------ T5

def test_t5():
    print("Glyph-ByT5 (T5 encoder)")
    from transformers import T5Config as HC, T5EncoderModel
    from hy15mlx.encoders import T5Config, T5Encoder
    kw = dict(d_model=48, d_kv=8, d_ff=96, num_heads=6, num_layers=3, vocab_size=1510,
              relative_attention_num_buckets=32, relative_attention_max_distance=128, layer_norm_epsilon=1e-6)
    ref = randomize(T5EncoderModel(HC(feed_forward_proj="gated-gelu", is_encoder_decoder=False, **kw)).eval(), 0.2)
    mine = T5Encoder(T5Config(**kw))
    load_into(mine, {k: v for k, v in to_mx(ref.state_dict()).items() if k != "encoder.embed_tokens.weight"})
    ids = torch.randint(3, 1510, (1, 40))
    mask = torch.tensor([[1] * 33 + [0] * 7])
    r = ref(input_ids=ids, attention_mask=mask.float())[0][:, :33]
    cmp("byt5 last_hidden_state (valid tokens)", r, mine(mx.array(ids[:, :33].numpy())))


# ------------------------------------------------------------------------------------------------ SigLIP

def test_siglip():
    print("SigLIP vision")
    from transformers import SiglipVisionConfig, SiglipVisionModel
    from hy15mlx.encoders import SiglipConfig, SiglipVision
    kw = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=2, patch_size=14,
              image_size=56, layer_norm_eps=1e-6)
    ref = randomize(SiglipVisionModel(SiglipVisionConfig(hidden_act="gelu_pytorch_tanh", **kw)).eval(), 0.2)
    mine = SiglipVision(SiglipConfig(**kw))

    def tf(k, a):
        return a.transpose(0, 2, 3, 1) if k.endswith("patch_embedding.weight") else a
    # transformers 5 keeps the tower at the top level of SiglipVisionModel; checkpoints (and our port) use the
    # `vision_model.` prefix that from_pretrained maps
    sd = {(k if k.startswith("vision_model.") else "vision_model." + k): v for k, v in to_mx(ref.state_dict(), tf).items()}
    load_into(mine, {k: v for k, v in sd.items() if not k.startswith("vision_model.head.")})
    px = torch.randn(1, 3, 56, 56)
    r = ref(pixel_values=px).last_hidden_state
    cmp("siglip last_hidden_state", r, mine(mx.array(px.permute(0, 2, 3, 1).numpy())))


# ------------------------------------------------------------------------------------------------ glue

def test_glue():
    print("Scheduler, buckets, resize")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.hunyuan_video1_5.image_processor import HunyuanVideo15ImageProcessor
    from PIL import Image
    from hy15mlx.pipeline import bucket_hw, resize_and_crop, sigmas_for
    for steps, shift in ((50, 5.0), (12, 7.0), (8, 7.0)):
        sch = FlowMatchEulerDiscreteScheduler(shift=shift)
        sch.set_timesteps(sigmas=np.linspace(1.0, 0.0, steps + 1)[:-1])
        cmp(f"sigmas(steps={steps},shift={shift})", sch.sigmas.double().numpy(), sigmas_for(steps, shift), 1e-6)
        cmp(f"timesteps(steps={steps},shift={shift})", sch.timesteps.double().numpy(),
            sigmas_for(steps, shift)[:-1] * 1000, 1e-6)
    vp = HunyuanVideo15ImageProcessor(vae_scale_factor=16)
    for hw in ((9, 16), (2160, 3840), (1080, 1920), (1000, 1000), (1920, 1080), (720, 1280)):
        assert tuple(vp.calculate_default_height_width(hw[0], hw[1], 640)) == tuple(bucket_hw(*hw)), hw
    print(f"  PASS buckets: 16:9 -> {bucket_hw(9, 16)} (h, w), 1:1 -> {bucket_hw(1, 1)}")
    RESULTS["buckets"] = {"ok": True, "16:9": bucket_hw(9, 16)}
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (700, 1100, 3), dtype=np.uint8))
    h, w = bucket_hw(700, 1100)
    ref = vp.resize(img, height=h, width=w, resize_mode="crop")
    cmp("resize_and_crop (PIL, uint8)", np.asarray(ref, np.float32), np.asarray(resize_and_crop(img, w, h), np.float32),
        1e-6)


def test_tokens():
    print("Prompt template (tokens only)")
    from transformers import AutoTokenizer
    from diffusers.pipelines.hunyuan_video1_5.pipeline_hunyuan_video1_5 import format_text_input
    from hy15mlx import loading
    from hy15mlx.pipeline import CROP_START, SYSTEM_MESSAGE, qwen_ids
    try:
        tok_dir = loading.shared_dir() / "tokenizer"
    except (RuntimeError, FileNotFoundError) as e:
        print(f"  SKIP (no tokenizer: {e})")
        RESULTS["tokens"] = {"ok": True, "skipped": True}
        return
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    p = "A red kite drifts over a green hill under a cloudy sky."
    ref = tok.apply_chat_template(format_text_input([p], SYSTEM_MESSAGE), add_generation_prompt=True, tokenize=True,
                                  return_dict=True, padding="max_length", max_length=1108, truncation=True,
                                  return_tensors="pt")
    n = int(ref.attention_mask.sum())
    mine = qwen_ids(tok, p)
    assert mine == ref.input_ids[0, :n].tolist(), "token ids differ"
    head = tok.decode(mine[CROP_START - 3:CROP_START])
    tail = tok.decode(mine[CROP_START:CROP_START + 6])
    print(f"  PASS {n} tokens; crop boundary ...{head!r} | {tail!r}...")
    RESULTS["tokens"] = {"ok": True, "n": n, "crop_head": head, "crop_tail": tail}


if __name__ == "__main__":
    for f in (test_glue, test_tokens, test_dit, test_vae, test_qwen, test_t5, test_siglip):
        try:
            f()
        except Exception as e:  # keep going, report at the end
            import traceback
            traceback.print_exc()
            RESULTS[f.__name__] = {"ok": False, "error": repr(e)}
    out = HERE / "results" / "parity_cpu.json"  # local output, ignored by git
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(RESULTS, indent=2) + "\n")
    bad = [k for k, v in RESULTS.items() if not v.get("ok")]
    print("\nALL PASS" if not bad else f"\nFAILED: {bad}")
    sys.exit(1 if bad else 0)
