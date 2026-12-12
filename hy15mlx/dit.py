"""HunyuanVideo 1.5 diffusion transformer (8.3B, 54 dual-stream blocks) in MLX.

Follows diffusers `HunyuanVideo15Transformer3DModel` (pinned commit in RESULTS.md) module for module,
with the same parameter names, so the diffusers-format checkpoint loads without renaming.

Two deliberate changes from the CUDA code, both exact for every token that reaches the output:
  * Padding tokens are dropped instead of masked. The reference pads the text streams to fixed lengths
    (1000 Qwen tokens, 256 ByT5 tokens, 729 image tokens), moves the valid ones to the front and builds a
    [S, S] boolean mask. A valid token never attends to a padded one, and padded tokens never feed the
    output, so running batch 1 with only the valid tokens gives the same numbers with no mask at all.
    That lets MLX use its fused attention kernel without materialising a 50k x 50k mask.
  * CFG runs as two batch-1 passes rather than one batch-2 pass (cond and uncond have different valid
    token counts once padding is gone).
Latents are channels-last here: (B, T, H, W, C).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class DiTConfig:
    in_channels: int = 65
    out_channels: int = 32
    num_attention_heads: int = 16
    attention_head_dim: int = 128
    num_layers: int = 54
    num_refiner_layers: int = 2
    mlp_ratio: float = 4.0
    text_embed_dim: int = 3584
    text_embed_2_dim: int = 1472
    image_embed_dim: int = 1152
    rope_theta: float = 256.0
    rope_axes_dim: tuple = (16, 56, 56)
    target_size: int = 640
    task_type: str = "i2v"
    use_meanflow: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "DiTConfig":
        keys = cls.__dataclass_fields__.keys()
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in keys}
        return cls(**kw)

    @property
    def hidden(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


# ----------------------------------------------------------------------------------------------- helpers

def timestep_proj(t: mx.array, dim: int = 256, max_period: float = 10000.0) -> mx.array:
    """diffusers get_timestep_embedding(flip_sin_to_cos=True, downscale_freq_shift=0), in float32."""
    half = dim // 2
    exponent = -math.log(max_period) * mx.arange(half, dtype=mx.float32) / half
    emb = t.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    return mx.concatenate([mx.cos(emb), mx.sin(emb)], axis=-1)


def layer_norm(x: mx.array, weight=None, bias=None, eps: float = 1e-6) -> mx.array:
    """LayerNorm computed in float32 (as torch does under autocast), cast back."""
    return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, eps).astype(x.dtype)


class LayerNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        if affine:
            self.weight = mx.ones((dims,))
            self.bias = mx.zeros((dims,))

    def __call__(self, x):
        w = self.weight.astype(mx.float32) if "weight" in self else None
        b = self.bias.astype(mx.float32) if "bias" in self else None
        return layer_norm(x, w, b, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x):
        # diffusers RMSNorm: variance in fp32, then multiply by weight in the weight's dtype
        y = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps).astype(self.weight.dtype)
        return (y * self.weight).astype(x.dtype)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class TextProjection(nn.Module):  # PixArtAlphaTextProjection(act_fn="silu")
    def __init__(self, in_features: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class Proj(nn.Module):
    """Holds `.proj` so FeedForward keys read ff.net.0.proj like diffusers."""

    def __init__(self, i: int, o: int):
        super().__init__()
        self.proj = nn.Linear(i, o)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: float, act: str):
        super().__init__()
        inner = int(dim * mult)
        self.act = act
        self.net = [Proj(dim, inner), nn.Identity(), nn.Linear(inner, dim)]

    def __call__(self, x):
        h = self.net[0].proj(x)
        h = nn.gelu_approx(h) if self.act == "gelu_tanh" else nn.silu(h)
        return self.net[2](h)


def sdpa(q, k, v, scale):
    """q, k, v: (B, S, H, D) -> (B, S, H*D). Fused MLX attention, no mask."""
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    b, h, s, d = o.shape
    return o.transpose(0, 2, 1, 3).reshape(b, s, h * d)


# ----------------------------------------------------------------------------------------------- RoPE

def rope_cos_sin(t: int, h: int, w: int, axes_dim=(16, 56, 56), theta: float = 256.0):
    """diffusers HunyuanVideo15RotaryPosEmbed + get_1d_rotary_pos_embed(use_real=True,
    repeat_interleave_real=True). Returns float32 (S, 128) cos and sin, S = t*h*w in (t, h, w) order."""
    grids = mx.meshgrid(mx.arange(t, dtype=mx.float32), mx.arange(h, dtype=mx.float32),
                        mx.arange(w, dtype=mx.float32), indexing="ij")
    coss, sins = [], []
    for g, d in zip(grids, axes_dim):
        freqs = 1.0 / (theta ** (mx.arange(0, d, 2, dtype=mx.float32)[: d // 2] / d))
        f = g.reshape(-1)[:, None] * freqs[None, :]
        coss.append(mx.repeat(mx.cos(f), 2, axis=1))
        sins.append(mx.repeat(mx.sin(f), 2, axis=1))
    return mx.concatenate(coss, axis=1), mx.concatenate(sins, axis=1)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: (B, S, H, D); interleaved pairs (x0, x1) -> (x0 cos - x1 sin, x1 cos + x0 sin), in fp32."""
    xf = x.astype(mx.float32)
    pairs = xf.reshape(*xf.shape[:-1], -1, 2)
    rot = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(xf.shape)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return (xf * c + rot * s).astype(x.dtype)


# ----------------------------------------------------------------------------------------------- refiner

class RefinerAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = [nn.Linear(dim, dim)]

    def __call__(self, x):
        b, s, _ = x.shape
        sh = (b, s, self.heads, -1)
        q, k, v = self.to_q(x).reshape(sh), self.to_k(x).reshape(sh), self.to_v(x).reshape(sh)
        o = sdpa(q, k, v, 1.0 / math.sqrt(q.shape[-1]))
        return self.to_out[0](o)


class AdaNorm(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.linear = nn.Linear(dim, out)

    def __call__(self, temb):
        g = self.linear(nn.silu(temb))
        a, b = mx.split(g, 2, axis=-1)
        return a[:, None], b[:, None]


class RefinerBlock(nn.Module):
    def __init__(self, heads: int, head_dim: int, mlp_ratio: float):
        super().__init__()
        dim = heads * head_dim
        self.norm1 = LayerNorm(dim, eps=1e-6)
        self.attn = RefinerAttention(dim, heads)
        self.norm2 = LayerNorm(dim, eps=1e-6)
        self.ff = FeedForward(dim, mlp_ratio, "silu")
        self.norm_out = AdaNorm(dim, 2 * dim)

    def __call__(self, x, temb):
        a = self.attn(self.norm1(x))
        gate_msa, gate_mlp = self.norm_out(temb)
        x = x + a * gate_msa
        x = x + self.ff(self.norm2(x)) * gate_mlp
        return x


class IndividualTokenRefiner(nn.Module):
    def __init__(self, heads, head_dim, layers, mlp_ratio=4.0):
        super().__init__()
        self.refiner_blocks = [RefinerBlock(heads, head_dim, mlp_ratio) for _ in range(layers)]


class CombinedTimestepTextProj(nn.Module):
    def __init__(self, dim: int, pooled_dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, dim)
        self.text_embedder = TextProjection(pooled_dim, dim)

    def __call__(self, t, pooled):
        temb = self.timestep_embedder(timestep_proj(t).astype(pooled.dtype))
        return temb + self.text_embedder(pooled)


class TokenRefiner(nn.Module):
    def __init__(self, in_channels, heads, head_dim, layers):
        super().__init__()
        dim = heads * head_dim
        self.time_text_embed = CombinedTimestepTextProj(dim, in_channels)
        self.proj_in = nn.Linear(in_channels, dim)
        self.token_refiner = IndividualTokenRefiner(heads, head_dim, layers)

    def __call__(self, x, t):
        """x: (1, L, 3584), valid tokens only (the mean over them = the reference's masked mean)."""
        pooled = mx.mean(x.astype(mx.float32), axis=1).astype(x.dtype)
        temb = self.time_text_embed(t, pooled)
        x = self.proj_in(x)
        for blk in self.token_refiner.refiner_blocks:
            x = blk(x, temb)
        return x


class ByT5Projection(nn.Module):
    def __init__(self, in_features, hidden, out):
        super().__init__()
        self.norm = LayerNorm(in_features, eps=1e-5)
        self.linear_1 = nn.Linear(in_features, hidden)
        self.linear_2 = nn.Linear(hidden, hidden)
        self.linear_3 = nn.Linear(hidden, out)

    def __call__(self, x):
        x = nn.gelu(self.linear_1(self.norm(x)))
        x = nn.gelu(self.linear_2(x))
        return self.linear_3(x)


class ImageProjection(nn.Module):
    def __init__(self, in_channels, hidden):
        super().__init__()
        self.norm_in = LayerNorm(in_channels, eps=1e-5)
        self.linear_1 = nn.Linear(in_channels, in_channels)
        self.linear_2 = nn.Linear(in_channels, hidden)
        self.norm_out = LayerNorm(hidden, eps=1e-5)

    def __call__(self, x):
        x = nn.gelu(self.linear_1(self.norm_in(x)))
        return self.norm_out(self.linear_2(x))


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int, use_meanflow: bool):
        super().__init__()
        self.timestep_embedder = TimestepEmbedding(256, dim)
        if use_meanflow:
            self.timestep_embedder_r = TimestepEmbedding(256, dim)

    def __call__(self, t, t_r=None, dtype=mx.bfloat16):
        emb = self.timestep_embedder(timestep_proj(t).astype(dtype))
        if t_r is not None and "timestep_embedder_r" in self:
            emb = emb + self.timestep_embedder_r(timestep_proj(t_r).astype(dtype))
        return emb


# ----------------------------------------------------------------------------------------------- main blocks

class AdaLayerNormZero(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, 6 * dim)

    def __call__(self, x, temb):
        e = self.linear(nn.silu(temb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(e, 6, axis=-1)
        x = layer_norm(x) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class JointAttention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.add_q_proj, self.add_k_proj, self.add_v_proj = (nn.Linear(dim, dim), nn.Linear(dim, dim),
                                                              nn.Linear(dim, dim))
        self.norm_q, self.norm_k = RMSNorm(head_dim), RMSNorm(head_dim)
        self.norm_added_q, self.norm_added_k = RMSNorm(head_dim), RMSNorm(head_dim)
        self.to_out = [nn.Linear(dim, dim)]
        self.to_add_out = nn.Linear(dim, dim)

    def __call__(self, x, c, cos, sin):
        b, n, _ = x.shape
        m = c.shape[1]
        sh_x, sh_c = (b, n, self.heads, -1), (b, m, self.heads, -1)
        q = apply_rope(self.norm_q(self.to_q(x).reshape(sh_x)), cos, sin)
        k = apply_rope(self.norm_k(self.to_k(x).reshape(sh_x)), cos, sin)
        v = self.to_v(x).reshape(sh_x)
        cq = self.norm_added_q(self.add_q_proj(c).reshape(sh_c))
        ck = self.norm_added_k(self.add_k_proj(c).reshape(sh_c))
        cv = self.add_v_proj(c).reshape(sh_c)
        q = mx.concatenate([q, cq], axis=1)
        k = mx.concatenate([k, ck], axis=1)
        v = mx.concatenate([v, cv], axis=1)
        o = sdpa(q, k, v, 1.0 / math.sqrt(q.shape[-1]))
        return self.to_out[0](o[:, :n]), self.to_add_out(o[:, n:])


class TransformerBlock(nn.Module):
    def __init__(self, heads: int, head_dim: int, mlp_ratio: float):
        super().__init__()
        dim = heads * head_dim
        self.norm1 = AdaLayerNormZero(dim)
        self.norm1_context = AdaLayerNormZero(dim)
        self.attn = JointAttention(dim, heads, head_dim)
        self.ff = FeedForward(dim, mlp_ratio, "gelu_tanh")
        self.ff_context = FeedForward(dim, mlp_ratio, "gelu_tanh")

    def __call__(self, x, c, temb, cos, sin):
        nx, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(x, temb)
        nc, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_context(c, temb)
        a, ca = self.attn(nx, nc, cos, sin)
        x = x + a * gate_msa[:, None]
        c = c + ca * c_gate_msa[:, None]
        nx = layer_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        nc = layer_norm(c) * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
        x = x + gate_mlp[:, None] * self.ff(nx)
        c = c + c_gate_mlp[:, None] * self.ff_context(nc)
        return x, c


class PatchEmbed(nn.Module):
    """Conv3d with a 1x1x1 kernel == a Linear over channels. Weight kept in conv layout
    (O, 1, 1, 1, I) after conversion; applied as a matmul."""

    def __init__(self, cin: int, dim: int):
        super().__init__()
        self.proj = nn.Linear(cin, dim)


class NormOut(nn.Module):  # AdaLayerNormContinuous(elementwise_affine=False): note scale first, then shift
    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, 2 * dim)

    def __call__(self, x, temb):
        e = self.linear(nn.silu(temb))
        scale, shift = mx.split(e, 2, axis=-1)
        return layer_norm(x) * (1 + scale)[:, None] + shift[:, None]


class Embedding(nn.Module):
    def __init__(self, n: int, dim: int):
        super().__init__()
        self.weight = mx.zeros((n, dim))


class HunyuanVideo15Transformer(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.cfg = cfg
        d, H, hd = cfg.hidden, cfg.num_attention_heads, cfg.attention_head_dim
        self.x_embedder = PatchEmbed(cfg.in_channels, d)
        self.image_embedder = ImageProjection(cfg.image_embed_dim, d)
        self.context_embedder = TokenRefiner(cfg.text_embed_dim, H, hd, cfg.num_refiner_layers)
        self.context_embedder_2 = ByT5Projection(cfg.text_embed_2_dim, 2048, d)
        self.time_embed = TimeEmbedding(d, cfg.use_meanflow)
        self.cond_type_embed = Embedding(3, d)
        self.transformer_blocks = [TransformerBlock(H, hd, cfg.mlp_ratio) for _ in range(cfg.num_layers)]
        self.norm_out = NormOut(d)
        self.proj_out = nn.Linear(d, cfg.out_channels)

    # Context tokens depend on t through the refiner, so they are rebuilt every step (cheap: ~1k tokens).
    def build_context(self, t, text, byt5=None, image=None):
        """text: (1, L1, 3584) valid Qwen tokens; byt5: (1, L2, 1472) valid glyph tokens or None;
        image: (1, 729, 1152) SigLIP tokens or None (T2V). Returns (1, L, D) in the reference's
        [image, byt5, text] order."""
        ct = self.cond_type_embed.weight
        parts = []
        if image is not None:
            parts.append(self.image_embedder(image) + ct[2])
        if byt5 is not None and byt5.shape[1] > 0:
            parts.append(self.context_embedder_2(byt5) + ct[1])
        parts.append(self.context_embedder(text, t) + ct[0])
        return mx.concatenate(parts, axis=1)

    def __call__(self, latent_in, t, text, byt5=None, image=None, t_r=None, rope=None, block_hook=None):
        """latent_in: (1, T, H, W, 65) = [noisy latents | cond latents | mask], channels-last.
        t, t_r: (1,) float32 timesteps on the 0..1000 scale. Returns velocity (1, T, H, W, 32)."""
        b, T, Hh, W, _ = latent_in.shape
        dtype = self.proj_out.weight.dtype
        if rope is None:
            rope = rope_cos_sin(T, Hh, W, self.cfg.rope_axes_dim, self.cfg.rope_theta)
        cos, sin = rope
        temb = self.time_embed(t, t_r, dtype=dtype)
        x = self.x_embedder.proj(latent_in.reshape(b, T * Hh * W, -1).astype(dtype))
        c = self.build_context(t, text.astype(dtype), None if byt5 is None else byt5.astype(dtype),
                               None if image is None else image.astype(dtype))
        for i, block in enumerate(self.transformer_blocks):
            x, c = block(x, c, temb, cos, sin)
            if block_hook is not None:
                block_hook(i, x, c)
        x = self.proj_out(self.norm_out(x, temb))
        return x.reshape(b, T, Hh, W, -1)
