"""Conditioning encoders for HunyuanVideo 1.5 in MLX.

* Qwen2.5-VL-7B text model (the language half only; the checkpoint ships `Qwen2_5_VLTextModel`).
  HunyuanVideo reads hidden_states[-3]: the un-normed output of decoder layer 26 of 28, so layers 26-27,
  the final norm and the LM head are never loaded. For text-only input the three M-RoPE sections get the
  same position ids, which makes M-RoPE identical to ordinary (rotate-half) RoPE.
* Glyph-ByT5 (a T5 encoder, 12 layers, d_model 1472): only used when the prompt has quoted text.
* SigLIP so400m/14 @384 vision tower (I2V only): `last_hidden_state`, 729 tokens x 1152.

Inputs are the *valid* tokens only (the reference pads right and masks; see dit.py for why that is exact).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

# ----------------------------------------------------------------------------------------------- Qwen2.5


@dataclass
class QwenConfig:
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    num_hidden_layers: int = 28
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    vocab_size: int = 152064

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class QwenRMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x):
        # HF Qwen2RMSNorm: normalise in fp32, cast back to the input dtype, then scale
        y = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps).astype(x.dtype)
        return self.weight * y


class QwenAttention(nn.Module):
    def __init__(self, c: QwenConfig):
        super().__init__()
        self.nh, self.nkv = c.num_attention_heads, c.num_key_value_heads
        self.hd = c.hidden_size // c.num_attention_heads
        self.theta = c.rope_theta
        self.q_proj = nn.Linear(c.hidden_size, self.nh * self.hd, bias=True)
        self.k_proj = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=True)
        self.v_proj = nn.Linear(c.hidden_size, self.nkv * self.hd, bias=True)
        self.o_proj = nn.Linear(self.nh * self.hd, c.hidden_size, bias=False)

    def __call__(self, x, mask):
        b, s, _ = x.shape
        q = self.q_proj(x).reshape(b, s, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        # HF computes cos/sin in fp32 and rotates in the activation dtype; rope in fp32 then cast is closest
        q = mx.fast.rope(q.astype(mx.float32), self.hd, traditional=False, base=self.theta, scale=1.0,
                         offset=0).astype(x.dtype)
        k = mx.fast.rope(k.astype(mx.float32), self.hd, traditional=False, base=self.theta, scale=1.0,
                         offset=0).astype(x.dtype)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.hd), mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, s, -1))


class QwenMLP(nn.Module):
    def __init__(self, c: QwenConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenLayer(nn.Module):
    def __init__(self, c: QwenConfig):
        super().__init__()
        self.input_layernorm = QwenRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.self_attn = QwenAttention(c)
        self.post_attention_layernorm = QwenRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp = QwenMLP(c)

    def __call__(self, x, mask):
        x = x + self.self_attn(self.input_layernorm(x), mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class QwenTextEncoder(nn.Module):
    """Runs only the layers whose output HunyuanVideo reads: num_hidden_layers - skip."""

    def __init__(self, c: QwenConfig, skip: int = 2):
        super().__init__()
        self.n_run = c.num_hidden_layers - skip
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = [QwenLayer(c) for _ in range(self.n_run)]

    def __call__(self, ids: mx.array) -> mx.array:
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x, "causal")
        return x


# ----------------------------------------------------------------------------------------------- T5 (Glyph-ByT5)


@dataclass
class T5Config:
    d_model: int = 1472
    d_kv: int = 64
    d_ff: int = 3584
    num_heads: int = 6
    num_layers: int = 12
    vocab_size: int = 1510
    relative_attention_num_buckets: int = 32
    relative_attention_max_distance: int = 128
    layer_norm_epsilon: float = 1e-6

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class T5LayerNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((d,))

    def __call__(self, x):
        y = mx.fast.rms_norm(x.astype(mx.float32), None, self.eps)
        return (self.weight * y.astype(self.weight.dtype))


def t5_relative_bucket(rel, num_buckets=32, max_distance=128):
    """HF T5Attention._relative_position_bucket, bidirectional."""
    num_buckets //= 2
    ret = (rel > 0).astype(mx.int32) * num_buckets
    n = mx.abs(rel)
    max_exact = num_buckets // 2
    is_small = n < max_exact
    nf = mx.maximum(n.astype(mx.float32), 1.0)
    large = max_exact + (mx.log(nf / max_exact) / math.log(max_distance / max_exact)
                         * (num_buckets - max_exact)).astype(mx.int32)
    large = mx.minimum(large, num_buckets - 1)
    return ret + mx.where(is_small, n, large)


class T5Attention(nn.Module):
    def __init__(self, c: T5Config, has_bias: bool):
        super().__init__()
        inner = c.num_heads * c.d_kv
        self.c = c
        self.q = nn.Linear(c.d_model, inner, bias=False)
        self.k = nn.Linear(c.d_model, inner, bias=False)
        self.v = nn.Linear(c.d_model, inner, bias=False)
        self.o = nn.Linear(inner, c.d_model, bias=False)
        if has_bias:
            self.relative_attention_bias = nn.Embedding(c.relative_attention_num_buckets, c.num_heads)

    def position_bias(self, s):
        pos = mx.arange(s)
        rel = pos[None, :] - pos[:, None]  # memory - query
        buckets = t5_relative_bucket(rel, self.c.relative_attention_num_buckets,
                                     self.c.relative_attention_max_distance)
        return self.relative_attention_bias(buckets).transpose(2, 0, 1)[None]  # (1, H, S, S)

    def __call__(self, x, bias):
        b, s, _ = x.shape
        sh = (b, s, self.c.num_heads, self.c.d_kv)
        q, k, v = (f(x).reshape(sh).transpose(0, 2, 1, 3) for f in (self.q, self.k, self.v))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=bias.astype(q.dtype))
        return self.o(o.transpose(0, 2, 1, 3).reshape(b, s, -1))


class T5SelfAttnLayer(nn.Module):
    def __init__(self, c, has_bias):
        super().__init__()
        self.SelfAttention = T5Attention(c, has_bias)
        self.layer_norm = T5LayerNorm(c.d_model, c.layer_norm_epsilon)


class T5DenseGated(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wi_0 = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.wi_1 = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.wo = nn.Linear(c.d_ff, c.d_model, bias=False)

    def __call__(self, x):
        return self.wo(nn.gelu_approx(self.wi_0(x)) * self.wi_1(x))


class T5FFLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.DenseReluDense = T5DenseGated(c)
        self.layer_norm = T5LayerNorm(c.d_model, c.layer_norm_epsilon)


class T5Block(nn.Module):
    def __init__(self, c, has_bias):
        super().__init__()
        self.layer = [T5SelfAttnLayer(c, has_bias), T5FFLayer(c)]


class T5Stack(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = [T5Block(c, i == 0) for i in range(c.num_layers)]
        self.final_layer_norm = T5LayerNorm(c.d_model, c.layer_norm_epsilon)


class T5Encoder(nn.Module):
    def __init__(self, c: T5Config):
        super().__init__()
        self.shared = nn.Embedding(c.vocab_size, c.d_model)
        self.encoder = T5Stack(c)

    def __call__(self, ids):
        x = self.shared(ids)
        bias = self.encoder.block[0].layer[0].SelfAttention.position_bias(ids.shape[1])
        for blk in self.encoder.block:
            sa, ff = blk.layer
            x = x + sa.SelfAttention(sa.layer_norm(x), bias)
            x = x + ff.DenseReluDense(ff.layer_norm(x))
        return self.encoder.final_layer_norm(x)


# ----------------------------------------------------------------------------------------------- SigLIP


@dataclass
class SiglipConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_attention_heads: int = 16
    num_hidden_layers: int = 27
    patch_size: int = 14
    image_size: int = 384
    layer_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class SiglipAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.num_attention_heads
        d = c.hidden_size
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def __call__(self, x):
        b, s, d = x.shape
        sh = (b, s, self.h, d // self.h)
        q, k, v = (f(x).reshape(sh).transpose(0, 2, 1, 3) for f in (self.q_proj, self.k_proj, self.v_proj))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // self.h) ** -0.5)
        return self.out_proj(o.transpose(0, 2, 1, 3).reshape(b, s, d))


class SiglipMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c.hidden_size, c.intermediate_size)
        self.fc2 = nn.Linear(c.intermediate_size, c.hidden_size)

    def __call__(self, x):
        return self.fc2(nn.gelu_approx(self.fc1(x)))


class SiglipLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.self_attn = SiglipAttention(c)
        self.layer_norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = SiglipMLP(c)

    def __call__(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class SiglipEmbeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, c.hidden_size, c.patch_size, stride=c.patch_size)
        self.position_embedding = nn.Embedding((c.image_size // c.patch_size) ** 2, c.hidden_size)


class SiglipEncoderStack(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = [SiglipLayer(c) for _ in range(c.num_hidden_layers)]


class SiglipVisionTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embeddings = SiglipEmbeddings(c)
        self.encoder = SiglipEncoderStack(c)
        self.post_layernorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)


class SiglipVision(nn.Module):
    def __init__(self, c: SiglipConfig):
        super().__init__()
        self.vision_model = SiglipVisionTransformer(c)

    def __call__(self, pixels_nhwc: mx.array) -> mx.array:
        """pixels: (B, 384, 384, 3) normalised to [-1, 1]. Returns last_hidden_state (B, 729, 1152)."""
        vm = self.vision_model
        x = vm.embeddings.patch_embedding(pixels_nhwc.astype(vm.post_layernorm.weight.dtype))
        b = x.shape[0]
        x = x.reshape(b, -1, x.shape[-1]) + vm.embeddings.position_embedding.weight[None]
        for layer in vm.encoder.layers:
            x = layer(x)
        return vm.post_layernorm(x)
