"""HunyuanVideo 1.5 3D causal VAE (16x spatial, 4x temporal, 32 latent channels) in MLX.

Follows diffusers `AutoencoderKLHunyuanVideo15`. Tensors are channels-last: (B, T, H, W, C).
Conv weights are converted at load time from torch (O, I, kT, kH, kW) to MLX (O, kT, kH, kW, I).

Memory: a 3x3x3 conv over a full 121-frame tile would need a large im2col buffer, so every causal conv
runs in chunks of output frames, each reading only its own frames plus the 2-frame causal halo. A conv
only looks 2 frames back, so the chunked result is identical to the whole-clip conv. The only global op
in time is the mid-block attention (frame-causal, at 1/16 resolution), which runs whole.
Spatial tiling follows the reference `tiled_decode` (256 px tiles, 25% overlap, linear blend).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class VAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 32
    block_out_channels: tuple = (128, 256, 512, 1024, 1024)
    layers_per_block: int = 2
    spatial_compression_ratio: int = 16
    temporal_compression_ratio: int = 4
    downsample_match_channel: bool = True
    upsample_match_channel: bool = True
    scaling_factor: float = 1.03682

    @classmethod
    def from_dict(cls, d):
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**kw)


# Max elements of one conv output chunk (frames x H x W x Cout); keeps each conv call to ~0.5-1 GB.
CONV_CHUNK_ELEMS = 256 * 1024 * 1024


class Conv3d(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.k = k
        self.weight = mx.zeros((cout, k, k, k, cin))
        self.bias = mx.zeros((cout,))


class CausalConv3d(nn.Module):
    """Replicate-pad (W 1/1, H 1/1, T k-1/0) then a valid 3D conv, chunked over output frames."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = Conv3d(cin, cout, k)

    def __call__(self, x):
        k = self.conv.k
        p = k // 2
        x = mx.pad(x, [(0, 0), (k - 1, 0), (p, p), (p, p), (0, 0)], mode="edge")
        w, b = self.conv.weight, self.conv.bias
        if w.dtype != x.dtype:
            w, b = w.astype(x.dtype), b.astype(x.dtype)
        t_out = x.shape[1] - (k - 1)
        per_frame = (x.shape[2] - 2 * p) * (x.shape[3] - 2 * p) * w.shape[0]
        step = max(1, CONV_CHUNK_ELEMS // max(per_frame, 1))
        if step >= t_out:
            return mx.conv3d(x, w) + b
        outs = []
        for t0 in range(0, t_out, step):
            t1 = min(t_out, t0 + step)
            o = mx.conv3d(x[:, t0:t1 + k - 1], w) + b
            mx.eval(o)
            outs.append(o)
        return mx.concatenate(outs, axis=1)


class PointConv(nn.Module):
    """A 1x1x1 Conv3d (torch layout O,I,1,1,1) applied as a matmul over channels."""

    def __init__(self, cin, cout):
        super().__init__()
        self.weight = mx.zeros((cout, 1, 1, 1, cin))
        self.bias = mx.zeros((cout,))

    def __call__(self, x):
        w = self.weight.reshape(self.weight.shape[0], -1).astype(x.dtype)
        return x @ w.T + self.bias.astype(x.dtype)


class RMSNorm(nn.Module):
    """F.normalize over channels * sqrt(C) * gamma (+ bias). Normalised in fp32."""

    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = mx.ones((dim, 1, 1, 1))

    def __call__(self, x):
        xf = x.astype(mx.float32)
        n = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        y = (xf / mx.maximum(n, 1e-12)).astype(x.dtype)
        return y * (self.scale * self.gamma.reshape(-1).astype(x.dtype))


def silu(x):
    return x * mx.sigmoid(x)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout=None):
        super().__init__()
        cout = cout or cin
        self.norm1 = RMSNorm(cin)
        self.conv1 = CausalConv3d(cin, cout)
        self.norm2 = RMSNorm(cout)
        self.conv2 = CausalConv3d(cout, cout)
        if cin != cout:
            self.conv_shortcut = PointConv(cin, cout)

    def __call__(self, x):
        h = self.conv1(silu(self.norm1(x)))
        h = self.conv2(silu(self.norm2(h)))
        if "conv_shortcut" in self:
            x = self.conv_shortcut(x)
        out = h + x
        mx.eval(out)
        return out


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = RMSNorm(c)
        self.to_q, self.to_k, self.to_v = PointConv(c, c), PointConv(c, c), PointConv(c, c)
        self.proj_out = PointConv(c, c)

    def __call__(self, x):
        b, t, h, w, c = x.shape
        n = self.norm(x)
        q, k, v = (f(n).reshape(b, 1, t * h * w, c) for f in (self.to_q, self.to_k, self.to_v))
        hw = h * w
        frame = mx.arange(t * hw) // hw
        mask = frame[None, :] <= frame[:, None]  # query frame i sees key frames <= i
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(c), mask=mask)
        o = o.reshape(b, t, h, w, c)
        return self.proj_out(o) + x


# --- DCAE pixel-shuffle style rearranges, channels-last. Channel packing order is (r1, r2, r3, c). ---

def up_rearrange(x, r1, r2, r3):
    b, f, h, w, pc = x.shape
    c = pc // (r1 * r2 * r3)
    x = x.reshape(b, f, h, w, r1, r2, r3, c).transpose(0, 1, 4, 2, 5, 3, 6, 7)
    return x.reshape(b, f * r1, h * r2, w * r3, c)


def down_rearrange(x, r1, r2, r3):
    b, pf, ph, pw, c = x.shape
    f, h, w = pf // r1, ph // r2, pw // r3
    x = x.reshape(b, f, r1, h, r2, w, r3, c).transpose(0, 1, 3, 5, 2, 4, 6, 7)
    return x.reshape(b, f, h, w, r1 * r2 * r3 * c)


def group_mean(x, groups_out, g):
    """torch view(B, Cout, g, ...).mean(2) on channels-first == reshape(..., Cout, g).mean(-1)."""
    return mx.mean(x.reshape(*x.shape[:-1], groups_out, g).astype(mx.float32), axis=-1).astype(x.dtype)


class Upsample(nn.Module):
    def __init__(self, cin, cout, temporal):
        super().__init__()
        factor = 8 if temporal else 4
        self.conv = CausalConv3d(cin, cout * factor)
        self.temporal = temporal
        self.repeats = factor * cout // cin

    def __call__(self, x):
        h = self.conv(x)
        if self.temporal:
            hf = up_rearrange(h[:, :1], 1, 2, 2)
            hf = hf[..., : hf.shape[-1] // 2]
            xf = mx.repeat(up_rearrange(x[:, :1], 1, 2, 2), self.repeats // 2, axis=-1)
            if x.shape[1] > 1:
                hn = up_rearrange(h[:, 1:], 2, 2, 2)
                h = mx.concatenate([hf, hn], axis=1)
                xn = mx.repeat(up_rearrange(x[:, 1:], 2, 2, 2), self.repeats, axis=-1)
                sc = mx.concatenate([xf, xn], axis=1)
            else:
                h, sc = hf, xf
        else:
            h = up_rearrange(h, 1, 2, 2)
            sc = up_rearrange(mx.repeat(x, self.repeats, axis=-1), 1, 2, 2)
        out = h + sc
        mx.eval(out)
        return out


class Downsample(nn.Module):
    def __init__(self, cin, cout, temporal):
        super().__init__()
        factor = 8 if temporal else 4
        self.conv = CausalConv3d(cin, cout // factor)
        self.temporal = temporal
        self.group_size = factor * cin // cout

    def __call__(self, x):
        h = self.conv(x)
        if self.temporal:
            hf = down_rearrange(h[:, :1], 1, 2, 2)
            hf = mx.concatenate([hf, hf], axis=-1)
            cout = hf.shape[-1]
            xf = group_mean(down_rearrange(x[:, :1], 1, 2, 2), cout, self.group_size // 2)
            if x.shape[1] > 1:
                hn = down_rearrange(h[:, 1:], 2, 2, 2)
                h = mx.concatenate([hf, hn], axis=1)
                xn = group_mean(down_rearrange(x[:, 1:], 2, 2, 2), cout, self.group_size)
                sc = mx.concatenate([xf, xn], axis=1)
            else:
                h, sc = hf, xf
        else:
            h = down_rearrange(h, 1, 2, 2)
            sc = group_mean(down_rearrange(x, 1, 2, 2), h.shape[-1], self.group_size)
        out = h + sc
        mx.eval(out)
        return out


class MidBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.resnets = [ResnetBlock(c), ResnetBlock(c)]
        self.attentions = [AttnBlock(c)]

    def __call__(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class DownBlock(nn.Module):
    def __init__(self, cin, cout, layers, down_out, temporal):
        super().__init__()
        self.resnets = [ResnetBlock(cin if i == 0 else cout, cout) for i in range(layers)]
        if down_out is not None:
            self.downsamplers = [Downsample(cout, down_out, temporal)]

    def __call__(self, x):
        for r in self.resnets:
            x = r(x)
        if "downsamplers" in self:
            x = self.downsamplers[0](x)
        return x


class UpBlock(nn.Module):
    def __init__(self, cin, cout, layers, up_out, temporal):
        super().__init__()
        self.resnets = [ResnetBlock(cin if i == 0 else cout, cout) for i in range(layers)]
        if up_out is not None:
            self.upsamplers = [Upsample(cout, up_out, temporal)]

    def __call__(self, x):
        for r in self.resnets:
            x = r(x)
        if "upsamplers" in self:
            x = self.upsamplers[0](x)
        return x


class Encoder(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        boc = c.block_out_channels
        out_ch = 2 * c.latent_channels
        self.group_size = boc[-1] // out_ch
        self.conv_in = CausalConv3d(c.in_channels, boc[0])
        self.down_blocks = []
        cin = boc[0]
        n_sp = int(math.log2(c.spatial_compression_ratio))
        n_t_start = int(math.log2(c.spatial_compression_ratio // c.temporal_compression_ratio))
        for i, cout in enumerate(boc):
            if i < n_sp:
                down_out = boc[i + 1] if c.downsample_match_channel else cout
                self.down_blocks.append(DownBlock(cin, cout, c.layers_per_block, down_out, i >= n_t_start))
                cin = down_out
            else:
                self.down_blocks.append(DownBlock(cin, cout, c.layers_per_block, None, False))
                cin = cout
        self.mid_block = MidBlock(boc[-1])
        self.norm_out = RMSNorm(boc[-1])
        self.conv_out = CausalConv3d(boc[-1], out_ch)

    def __call__(self, x):
        x = self.conv_in(x)
        for blk in self.down_blocks:
            x = blk(x)
        x = self.mid_block(x)
        sc = group_mean(x, x.shape[-1] // self.group_size, self.group_size)
        return self.conv_out(silu(self.norm_out(x))) + sc


class Decoder(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        boc = list(reversed(c.block_out_channels))
        self.repeat = boc[0] // c.latent_channels
        self.conv_in = CausalConv3d(c.latent_channels, boc[0])
        self.mid_block = MidBlock(boc[0])
        self.up_blocks = []
        cin = boc[0]
        n_sp = int(math.log2(c.spatial_compression_ratio))
        n_t = int(math.log2(c.temporal_compression_ratio))
        for i, cout in enumerate(boc):
            if i < n_sp or i < n_t:
                up_out = boc[i + 1] if c.upsample_match_channel else cout
                self.up_blocks.append(UpBlock(cin, cout, c.layers_per_block + 1, up_out, i < n_t))
                cin = up_out
            else:
                self.up_blocks.append(UpBlock(cin, cout, c.layers_per_block + 1, None, False))
                cin = cout
        self.norm_out = RMSNorm(boc[-1])
        self.conv_out = CausalConv3d(boc[-1], c.out_channels)

    def __call__(self, z):
        x = self.conv_in(z) + mx.repeat(z, self.repeat, axis=-1)
        x = self.mid_block(x)
        for blk in self.up_blocks:
            x = blk(x)
        return self.conv_out(silu(self.norm_out(x)))


def _blend(a, b, extent, axis):
    """Reference blend_v / blend_h: b's first `extent` rows fade in over a's last `extent` rows."""
    extent = min(a.shape[axis], b.shape[axis], extent)
    if extent == 0:
        return b
    w = (mx.arange(extent, dtype=mx.float32) / extent)
    shape = [1] * b.ndim
    shape[axis] = extent
    w = w.reshape(shape)
    a_tail = mx.take(a, mx.arange(a.shape[axis] - extent, a.shape[axis]), axis=axis).astype(mx.float32)
    b_head = mx.take(b, mx.arange(extent), axis=axis).astype(mx.float32)
    mixed = (a_tail * (1 - w) + b_head * w).astype(b.dtype)
    rest = mx.take(b, mx.arange(extent, b.shape[axis]), axis=axis)
    return mx.concatenate([mixed, rest], axis=axis)


class AutoencoderKLHunyuanVideo15(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        self.cfg = c
        self.encoder = Encoder(c)
        self.decoder = Decoder(c)
        self.tile_sample = 256
        self.tile_latent = 256 // c.spatial_compression_ratio
        self.tile_overlap = 0.25

    def encode_mean(self, x):
        """x: (B, T, H, W, 3) in [-1, 1]. Returns the posterior mode (mean), un-scaled. No tiling: the
        I2V pipeline encodes a single frame."""
        moments = self.encoder(x)
        return moments[..., : self.cfg.latent_channels]

    def decode(self, z, tiled: bool = True, on_tile=None):
        """z: (B, T, H, W, 32), already divided by scaling_factor. Returns (B, 4(T-1)+1, 16H, 16W, 3)."""
        _, _, h, w, _ = z.shape
        if not tiled or (h <= self.tile_latent and w <= self.tile_latent):
            out = self.decoder(z)
            mx.eval(out)
            return out
        tl, ts = self.tile_latent, self.tile_sample
        stride = int(tl * (1 - self.tile_overlap))
        blend = int(ts * self.tile_overlap)
        limit = ts - blend
        rows = []
        n_tiles = len(range(0, h, stride)) * len(range(0, w, stride))
        k = 0
        for i in range(0, h, stride):
            row = []
            for j in range(0, w, stride):
                tile = self.decoder(z[:, :, i:i + tl, j:j + tl])
                mx.eval(tile)
                row.append(tile)
                k += 1
                if on_tile:
                    on_tile(k, n_tiles)
                mx.clear_cache()
            rows.append(row)
        out_rows = []
        for i, row in enumerate(rows):
            res = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = _blend(rows[i - 1][j], tile, blend, axis=2)
                if j > 0:
                    tile = _blend(row[j - 1], tile, blend, axis=3)
                row[j] = tile  # the reference blends in place, so later tiles see the blended neighbour
                res.append(tile[:, :, :limit, :limit])
            out_rows.append(mx.concatenate(res, axis=3))
        out = mx.concatenate(out_rows, axis=2)
        mx.eval(out)
        return out
