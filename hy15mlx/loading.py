"""Weight loading: diffusers-format safetensors -> MLX modules. Key names are kept; only layouts change
(conv kernels to channels-last, the DiT's 1x1x1 patch conv to a Linear)."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from .dit import DiTConfig, HunyuanVideo15Transformer
from .encoders import QwenConfig, QwenTextEncoder, SiglipConfig, SiglipVision, T5Config, T5Encoder
from .vae import AutoencoderKLHunyuanVideo15, VAEConfig

VARIANTS = ("480p_t2v", "480p_t2v_distilled", "480p_i2v", "480p_i2v_distilled", "480p_i2v_step_distilled")


_MODELS: Path | None = None


def set_models_dir(path) -> None:
    """Where download.sh put the weights: <dir>/shared/... and <dir>/<variant>/transformer/..."""
    global _MODELS
    _MODELS = Path(path).expanduser().resolve()


def models_dir() -> Path:
    if _MODELS is None and os.environ.get("HY15_MODELS"):
        set_models_dir(os.environ["HY15_MODELS"])
    if _MODELS is None:
        raise RuntimeError("no weights directory: pass --models-dir or set HY15_MODELS (see download.sh)")
    if not (_MODELS / "shared").is_dir():
        raise FileNotFoundError(f"{_MODELS / 'shared'} not found: run download.sh into {_MODELS} first")
    return _MODELS


def shared_dir() -> Path:
    return models_dir() / "shared"


def _load_dir(d: Path, filt=None) -> dict:
    out = {}
    for f in sorted(glob.glob(str(d / "*.safetensors"))):
        for k, v in mx.load(f).items():
            if filt is None or filt(k):
                out[k] = v
    if not out:
        raise FileNotFoundError(f"no safetensors in {d}")
    return out


def _apply(model, weights: dict, dtype, strict=True):
    want = dict(tree_flatten(model.parameters()))
    missing = sorted(set(want) - set(weights))
    extra = sorted(set(weights) - set(want))
    if strict and (missing or extra):
        raise ValueError(f"weight mismatch: missing {missing[:8]} ({len(missing)}), extra {extra[:8]} ({len(extra)})")
    items = []
    for k, v in weights.items():
        if k not in want:
            continue
        if tuple(v.shape) != tuple(want[k].shape):
            raise ValueError(f"{k}: checkpoint {v.shape} vs model {want[k].shape}")
        items.append((k, v.astype(dtype) if dtype is not None else v))
    # materialise in groups so an fp32 checkpoint never sits in memory whole next to its bf16 copy
    for i in range(0, len(items), 64):
        mx.eval([v for _, v in items[i:i + 64]])
    model.load_weights(items, strict=strict)
    mx.eval(model.parameters())
    return model


# ----------------------------------------------------------------------------------------------- DiT

def dit_dir(variant: str) -> Path:
    return models_dir() / variant / "transformer"


def load_dit(variant: str, dtype=mx.bfloat16, cache_bf16: bool = True) -> HunyuanVideo15Transformer:
    """Loads the transformer. fp32 checkpoints are converted once to a bf16 MLX copy next to them
    (`transformer-mlx-bf16/`) so later runs read 16.6 GB instead of 33 GB."""
    src = dit_dir(variant)
    cfg = DiTConfig.from_dict(json.loads((src / "config.json").read_text()))
    model = HunyuanVideo15Transformer(cfg)
    cache = models_dir() / variant / "transformer-mlx-bf16"
    if cache_bf16 and dtype == mx.bfloat16 and (cache / "model.safetensors").exists():
        w = mx.load(str(cache / "model.safetensors"))
        return _apply(model, w, None)
    w = _load_dir(src)
    w["x_embedder.proj.weight"] = w["x_embedder.proj.weight"].reshape(w["x_embedder.proj.weight"].shape[:2])
    _apply(model, w, dtype)
    del w
    if cache_bf16 and dtype == mx.bfloat16:
        cache.mkdir(exist_ok=True)
        tmp = cache / "model.tmp.safetensors"
        mx.save_safetensors(str(tmp), dict(tree_flatten(model.parameters())), metadata={"source": variant})
        os.replace(tmp, cache / "model.safetensors")
    return model


# ----------------------------------------------------------------------------------------------- encoders

def load_qwen(dtype=mx.bfloat16, skip: int = 2) -> QwenTextEncoder:
    d = shared_dir() / "text_encoder"
    cfg = QwenConfig.from_dict(json.loads((d / "config.json").read_text()))
    model = QwenTextEncoder(cfg, skip=skip)
    n = model.n_run

    def keep(k):
        if k.startswith("layers."):
            return int(k.split(".")[1]) < n
        return k == "embed_tokens.weight"
    return _apply(model, _load_dir(d, keep), dtype)


def load_t5(dtype=mx.float32) -> T5Encoder:
    d = shared_dir() / "text_encoder_2"
    cfg = T5Config.from_dict(json.loads((d / "config.json").read_text()))
    model = T5Encoder(cfg)
    return _apply(model, _load_dir(d, lambda k: k != "encoder.embed_tokens.weight"), dtype)


def load_siglip(dtype=mx.float32) -> SiglipVision:
    """fp32 by default: on real weights bf16 drifts to cosine 0.988 vs the fp32 reference (fp32: 1 - 1e-9)."""
    d = shared_dir() / "image_encoder"
    cfg = SiglipConfig.from_dict(json.loads((d / "config.json").read_text()))
    model = SiglipVision(cfg)
    w = _load_dir(d, lambda k: not k.startswith("vision_model.head."))
    k = "vision_model.embeddings.patch_embedding.weight"
    w[k] = w[k].transpose(0, 2, 3, 1)
    return _apply(model, w, dtype)


def _vae_weights(prefix: str) -> dict:
    d = shared_dir() / "vae"
    w = _load_dir(d, lambda k: k.startswith(prefix))
    for k in list(w):
        if k.endswith(".weight") and w[k].ndim == 5:
            w[k] = w[k].transpose(0, 2, 3, 4, 1)  # (O, I, kT, kH, kW) -> (O, kT, kH, kW, I)
    return w


def load_vae(dtype=mx.bfloat16, parts=("encoder", "decoder")) -> AutoencoderKLHunyuanVideo15:
    d = shared_dir() / "vae"
    cfg = VAEConfig.from_dict(json.loads((d / "config.json").read_text()))
    model = AutoencoderKLHunyuanVideo15(cfg)
    for p in ("encoder", "decoder"):
        if p not in parts:
            del model[p]  # never built into memory: the I2V encode and the decode run in different stages
    w = {}
    for p in parts:
        w.update(_vae_weights(p + "."))
    return _apply(model, w, dtype)
