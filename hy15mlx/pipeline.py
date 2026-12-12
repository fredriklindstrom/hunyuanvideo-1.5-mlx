"""End-to-end HunyuanVideo 1.5 480p T2V / I2V in MLX.

Stages run one after another in one process; each model is dropped before the next loads, so the peak is
the DiT (16.6 GB bf16) plus activations. Defaults match the scheduler and guider configs shipped with the
diffusers-format checkpoints:
  480p_t2v / 480p_i2v                 CFG 6.0, shift 5, 50 steps
  480p_t2v_distilled / _i2v_distilled CFG-distilled: guidance 1 (one pass per step), shift 5, 50 steps
  480p_i2v_step_distilled             meanflow, guidance 1, shift 7, 12 steps
"""

from __future__ import annotations

import gc
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from . import loading
from .dit import rope_cos_sin
from .measure import Probe

SYSTEM_MESSAGE = ("You are a helpful assistant. Describe the video by detailing the following aspects: \
        1. The main content and theme of the video. \
        2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects. \
        3. Actions, events, behaviors temporal relationships, physical movement changes of the objects. \
        4. background environment, light, style and atmosphere. \
        5. camera angles, movements, and transitions used in the video.")
CROP_START = 108
QWEN_MAX = 1000
BYT5_MAX = 256

DEFAULTS = {
    "480p_t2v": dict(guidance=6.0, shift=5.0, steps=50),
    "480p_i2v": dict(guidance=6.0, shift=5.0, steps=50),
    "480p_t2v_distilled": dict(guidance=1.0, shift=5.0, steps=50),
    "480p_i2v_distilled": dict(guidance=1.0, shift=5.0, steps=50),
    "480p_i2v_step_distilled": dict(guidance=1.0, shift=7.0, steps=12),
}


# ----------------------------------------------------------------------------------------------- sizes

def crop_size_list(base_size=640, patch=16, max_ratio=4.0):
    n = round((base_size / patch) ** 2)
    out, wp, hp = [], n, 1
    while wp > 0:
        if max(wp, hp) / min(wp, hp) <= max_ratio:
            out.append((wp * patch, hp * patch))
        if (hp + 1) * wp <= n:
            hp += 1
        else:
            wp -= 1
    return out


def bucket_hw(height: float, width: float, target=640):
    """diffusers calculate_default_height_width: the bucket tuples are read as (h, w)."""
    buckets = crop_size_list(target)
    ratios = np.array([round(float(h) / float(w), 5) for h, w in buckets])
    ar = float(height) / float(width)
    diff = ratios - ar
    idx = [(i, x) for i, x in enumerate(diff) if (x <= 0 if ar >= 1 else x >= 0)]
    i = min(idx, key=lambda p: abs(p[1]))[0]
    return buckets[i]


def resize_and_crop(img: Image.Image, width: int, height: int) -> Image.Image:
    """diffusers VaeImageProcessor._resize_and_crop with LANCZOS."""
    ratio, src_ratio = width / height, img.width / img.height
    src_w = width if ratio > src_ratio else img.width * height // img.height
    src_h = height if ratio <= src_ratio else img.height * width // img.width
    resized = img.resize((src_w, src_h), resample=Image.LANCZOS)
    res = Image.new("RGB", (width, height))
    res.paste(resized, box=(width // 2 - src_w // 2, height // 2 - src_h // 2))
    return res


# ----------------------------------------------------------------------------------------------- text

def glyph_text(prompt: str):
    m = re.findall(r"\"(.*?)\"|“(.*?)”", prompt)
    r = [a or b for a, b in m]
    r = list(dict.fromkeys(r)) if len(r) > 1 else r
    return (". ".join(f'Text "{t}"' for t in r) + ". ") if r else None


def qwen_ids(tokenizer, prompt: str) -> list[int]:
    conv = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": prompt if prompt else " "}]
    enc = tokenizer.apply_chat_template([conv], add_generation_prompt=True, tokenize=True, return_dict=True,
                                        truncation=True, max_length=QWEN_MAX + CROP_START)
    ids = enc["input_ids"][0]
    return list(ids)


def byt5_ids(tokenizer, text: str) -> list[int]:
    enc = tokenizer(text, truncation=True, max_length=BYT5_MAX, add_special_tokens=True)
    return list(enc["input_ids"])


@dataclass
class Cond:
    text: mx.array                      # (1, L, 3584) valid Qwen tokens after the template crop
    byt5: mx.array | None = None        # (1, L2, 1472) or None
    n_text: int = 0
    n_byt5: int = 0


def encode_prompts(prompts: list[str], log=print) -> list[Cond]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(loading.shared_dir() / "tokenizer"))
    qwen = loading.load_qwen()
    conds = []
    for p in prompts:
        ids = qwen_ids(tok, p)
        h = qwen(mx.array(ids)[None])[:, CROP_START:]
        mx.eval(h)
        conds.append(Cond(text=h, n_text=h.shape[1]))
        log(f"  qwen: {len(ids)} tokens, {h.shape[1]} after the template crop")
    del qwen
    gc.collect(); mx.clear_cache()
    glyphs = [glyph_text(p) for p in prompts]
    if any(glyphs):
        tok2 = AutoTokenizer.from_pretrained(str(loading.shared_dir() / "tokenizer_2"))
        t5 = loading.load_t5()
        for c, g in zip(conds, glyphs):
            if g:
                e = t5(mx.array(byt5_ids(tok2, g))[None])
                mx.eval(e)
                c.byt5, c.n_byt5 = e, e.shape[1]
                log(f"  byt5: {e.shape[1]} glyph tokens")
        del t5
        gc.collect(); mx.clear_cache()
    return conds


# ----------------------------------------------------------------------------------------------- image

def siglip_pixels(img: Image.Image) -> mx.array:
    """SiglipImageProcessor: resize to 384x384 (bicubic, aspect not kept), /255, (x-0.5)/0.5."""
    a = np.asarray(img.convert("RGB").resize((384, 384), resample=Image.BICUBIC), dtype=np.float32) / 255.0
    return mx.array((a - 0.5) / 0.5)[None]


def encode_image(img: Image.Image, log=print):
    """Returns (siglip tokens (1,729,1152), first-frame latent (1,1,h,w,32) * scaling_factor)."""
    sig = loading.load_siglip()
    emb = sig(siglip_pixels(img))
    mx.eval(emb)
    del sig
    gc.collect(); mx.clear_cache()
    vae = loading.load_vae(parts=("encoder",))
    x = mx.array(np.asarray(img, dtype=np.float32) / 255.0 * 2.0 - 1.0)[None, None]  # (1,1,H,W,3)
    lat = vae.encode_mean(x.astype(mx.bfloat16)) * vae.cfg.scaling_factor
    mx.eval(lat)
    log(f"  image: siglip {tuple(emb.shape)}, latent {tuple(lat.shape)}")
    del vae
    gc.collect(); mx.clear_cache()
    return emb, lat


# ----------------------------------------------------------------------------------------------- sampler

def sigmas_for(steps: int, shift: float) -> np.ndarray:
    """FlowMatchEulerDiscreteScheduler with sigmas=linspace(1,0,N+1)[:-1] and a static shift; a final 0."""
    s = np.linspace(1.0, 0.0, steps + 1)[:-1]
    s = shift * s / (1 + (shift - 1) * s)
    return np.append(s, 0.0).astype(np.float64)


@dataclass
class Settings:
    prompt: str
    variant: str
    negative_prompt: str = ""
    image: str | None = None
    frames: int = 121
    steps: int | None = None
    guidance: float | None = None
    shift: float | None = None
    seed: int = 42
    height: int | None = None
    width: int | None = None
    fps: int = 24
    vae_tiled: bool = True
    target_size: int = 640               # the 480p bucket base; tests use a small one
    noise: str | None = None             # .npy (1, T, H, W, 32) channels-last, to replay a fixed start
    extra: dict = field(default_factory=dict)

    def resolve(self):
        d = DEFAULTS[self.variant]
        self.steps = self.steps or d["steps"]
        self.guidance = d["guidance"] if self.guidance is None else self.guidance
        self.shift = d["shift"] if self.shift is None else self.shift
        if self.frames % 4 != 1:
            raise ValueError("frames must be 4k+1 (the VAE is 4x causal in time), e.g. 121")
        return self


def generate(s: Settings, out: Path, log=print) -> dict:
    s.resolve()
    is_i2v = "i2v" in s.variant
    if is_i2v and not s.image:
        raise ValueError(f"{s.variant} needs --image")
    if not is_i2v and s.image:
        raise ValueError(f"{s.variant} is text-only; use an i2v variant with --image")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = {"settings": {k: v for k, v in s.__dict__.items()}, "stages": {}}
    use_cfg = s.guidance > 1.0

    with Probe(mx) as total:
        # sizes
        img = None
        if is_i2v:
            src = Image.open(s.image).convert("RGB")
            h, w = bucket_hw(src.height, src.width, s.target_size)
            img = resize_and_crop(src, w, h)
        else:
            h, w = (s.height, s.width) if s.height else bucket_hw(9, 16, s.target_size)
        lt, lh, lw = (s.frames - 1) // 4 + 1, h // 16, w // 16
        rec["video"] = {"height": h, "width": w, "frames": s.frames, "latent": [lt, lh, lw],
                        "tokens": lt * lh * lw}
        log(f"{s.variant}: {w}x{h}, {s.frames} frames -> latent {lt}x{lh}x{lw} = {lt*lh*lw} tokens; "
            f"steps {s.steps}, guidance {s.guidance}, shift {s.shift}, seed {s.seed}")

        with Probe(mx) as p:
            conds = encode_prompts([s.prompt] + ([s.negative_prompt] if use_cfg else []), log)
        rec["stages"]["text"] = p.as_dict("text")

        image_emb = cond_lat = None
        if is_i2v:
            with Probe(mx) as p:
                image_emb, cond_lat = encode_image(img, log)
            rec["stages"]["image"] = p.as_dict("image")

        with Probe(mx) as p:
            dit = loading.load_dit(s.variant)
        rec["stages"]["dit_load"] = p.as_dict("dit_load")

        # noise, condition channels
        key = mx.random.key(s.seed)
        lat = mx.random.normal((1, lt, lh, lw, 32), key=key).astype(mx.float32)
        if s.noise:
            lat = mx.array(np.load(s.noise).astype(np.float32))
            assert lat.shape == (1, lt, lh, lw, 32), (lat.shape, (1, lt, lh, lw, 32))
        cond = mx.zeros((1, lt, lh, lw, 32), dtype=mx.bfloat16)
        mask = mx.zeros((1, lt, lh, lw, 1), dtype=mx.bfloat16)
        if is_i2v:
            cond = mx.concatenate([cond_lat.astype(mx.bfloat16), cond[:, 1:]], axis=1)
            mask = mx.concatenate([mx.ones((1, 1, lh, lw, 1), dtype=mx.bfloat16), mask[:, 1:]], axis=1)
        cond_mask = mx.concatenate([cond, mask], axis=-1)
        rope = rope_cos_sin(lt, lh, lw, dit.cfg.rope_axes_dim, dit.cfg.rope_theta)
        mx.eval(lat, cond_mask, *rope)
        sig = sigmas_for(s.steps, s.shift)
        meanflow = dit.cfg.use_meanflow
        img_tok = image_emb if is_i2v else None
        step_s = []
        with Probe(mx) as p:
            for i in range(s.steps):
                t0 = time.perf_counter()
                t = mx.array([sig[i] * 1000.0], dtype=mx.float32)
                t_r = mx.array([sig[i + 1] * 1000.0], dtype=mx.float32) if meanflow else None
                x_in = mx.concatenate([lat.astype(mx.bfloat16), cond_mask], axis=-1)
                v = dit(x_in, t, conds[0].text, conds[0].byt5, img_tok, t_r=t_r, rope=rope).astype(mx.float32)
                if use_cfg:
                    mx.eval(v)
                    vu = dit(x_in, t, conds[1].text, conds[1].byt5, img_tok, t_r=t_r, rope=rope).astype(mx.float32)
                    v = vu + s.guidance * (v - vu)
                lat = lat + float(sig[i + 1] - sig[i]) * v
                mx.eval(lat)
                step_s.append(time.perf_counter() - t0)
                log(f"  step {i+1}/{s.steps}  t={sig[i]*1000:7.2f}  {step_s[-1]:7.1f} s")
        rec["stages"]["denoise"] = p.as_dict("denoise")
        rec["step_seconds"] = [round(x, 2) for x in step_s]
        rec["s_per_step"] = round(float(np.mean(step_s)), 2)
        rec["s_per_step_excl_first"] = round(float(np.mean(step_s[1:])), 2) if len(step_s) > 1 else None
        del dit
        gc.collect(); mx.clear_cache()

        with Probe(mx) as p:
            vae = loading.load_vae(parts=("decoder",))
            z = (lat / vae.cfg.scaling_factor).astype(mx.bfloat16)
            video = vae.decode(z, tiled=s.vae_tiled, on_tile=lambda k, n: log(f"  vae tile {k}/{n}"))
            frames = np.array(mx.clip((video[0].astype(mx.float32) + 1) / 2, 0, 1) * 255).round().astype(np.uint8)
            del vae, video
            gc.collect(); mx.clear_cache()
        rec["stages"]["vae_decode"] = p.as_dict("vae_decode")
        write_mp4(frames, out, s.fps)
        if s.extra.get("save_frames"):
            np.save(out.with_suffix(".frames.npy"), frames)
        np.save(out.with_suffix(".latents.npy"), np.array(lat))
    rec["total"] = total.as_dict("total")
    rec["output"] = str(out)
    out.with_suffix(".json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
    return rec


def write_mp4(frames: np.ndarray, path: Path, fps: int):
    import imageio.v2 as imageio
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=9, pixelformat="yuv420p",
                           macro_block_size=16)
    for f in frames:
        w.append_data(f)
    w.close()
