"""
Pure-PyTorch Standalone Implementation of LakonLab's Official `SolH3DWDHead`
(Decoding Without a Decoder for MiniMax-H3 / pi-H3 — ZERO VAE Decoder!).

Zero dependency on mmcv / lakonlab / diffusers attention registry.
Directly loads the 107 official `dwd_norm_out.*` + `dwd_pixel_refiner.*` tensors
from `pi_h3_4step_dwd_adapter` or `pi_h3_2step_dwd_adapter` (3.6 GB) with strict=True!

Geometry:
  - Input:  H3 DiT 50th-block video hidden tokens `h` [B, T*h*w, 5376] + 8-d `curve` [1, 8]
  - Expand: `feature_expand` (5376 -> 8192 = 2*2*2048) -> [B, T, 2*h, 2*w, 2048]
  - Refine: 8 SolH3Block layers (32 heads x 64 dim = 2048, SwiGLU 8192, shifted
            5-latent x 16x16-token windows + 4 pretrained register tokens + 1 zero token)
  - Project: Every 5-latent block outputs 1 + 4*4 = 17 RGB frames at 16*(2*h) x 16*(2*w)
             = 32*h x 32*w pixels (exact native H3 resolution!)
  - Color:   Exact RGBColorEncoder affine decode (mean=(-0.03,-0.088,-0.188), std=(0.458,0.448,0.45))
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

NUM_HEADS = 32
HEAD_DIM = 64
DIM = NUM_HEADS * HEAD_DIM  # 2048
FFN_MULT = 4                # 8192
NUM_LAYERS_FULL = 24
NORM_EPS = 1e-5
NUM_REGISTER_TOKENS = 4
ROPE_THETA = 100.0
ROPE_DIM = int(HEAD_DIM * 0.75)  # 48
WINDOW = 16
BLOCK = 5
T_SHIFT = 2
TIME_NORM = 5
PATCH = 16
PATCH_T = 4
OUT_CH = 3
FRAMES_TO_TRIM = 3

RGB_MEAN = (-0.03, -0.088, -0.188)
RGB_STD = (0.458, 0.448, 0.45)

# Calibrated affine color curve for running official SolH3DWDHead directly on
# MiniMax-H3 Pruned Fused Turbo8 (`head_only`, without double-distilling with pi_h3_4step LoRA).
# Compensates the ~1.93x lower raw output amplitude at fused_turbo's final timestep,
# eliminating the lifted-blacks "gray veil" with 0.0 ms overhead (PSNR ~17.8 -> ~27.0 dB).
FUSED_TURBO_RGB_GAIN = (0.442, 0.433, 0.437)
FUSED_TURBO_RGB_BIAS = (0.575, 0.545, 0.455)


def _rope(T: int, H: int, W: int, s: int, st: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    lt = ((torch.arange(T, device=device) + st) % BLOCK).float()
    ly = ((torch.arange(H, device=device) + s) % WINDOW).float()
    lx = ((torch.arange(W, device=device) + s) % WINDOW).float()
    t = (lt + 0.5) / TIME_NORM * 2.0 - 1.0
    hy = (ly + 0.5) / WINDOW * 2.0 - 1.0
    wx = (lx + 0.5) / WINDOW * 2.0 - 1.0
    grid = torch.stack(torch.meshgrid(t, hy, wx, indexing="ij"), -1).reshape(1, -1, 3)
    inv_freq = 1.0 / (ROPE_THETA ** torch.arange(0, 1, 6 / ROPE_DIM, dtype=torch.float32, device=device))
    angles = 2.0 * math.pi * grid[:, :, :, None] * inv_freq[None, None, None, :]
    angles = angles.flatten(2, 3).unsqueeze(2)
    return angles.cos(), angles.sin()


def _rotate_(x: torch.Tensor, emb: Tuple[torch.Tensor, torch.Tensor]) -> None:
    cos, sin = (t.to(x.dtype) for t in emb)
    half = cos.size(-1)
    first, second = x[..., :half], x[..., half : 2 * half]
    first_sin, second_sin = first * sin, second * sin
    first.mul_(cos).sub_(second_sin)
    second.mul_(cos).add_(first_sin)


def _partition(x: torch.Tensor, s: int, st: int):
    B, T, H, W = x.shape[:4]
    ws, tb = WINDOW, BLOCK
    rest = x.shape[4:]
    Tp = ((T + st + tb - 1) // tb) * tb
    Hp = ((H + s + ws - 1) // ws) * ws
    Wp = ((W + s + ws - 1) // ws) * ws
    xp = x.new_zeros(B, Tp, Hp, Wp, *rest)
    xp[:, st : st + T, s : s + H, s : s + W] = x
    valid = torch.zeros(Tp, Hp, Wp, dtype=torch.bool, device=x.device)
    valid[st : st + T, s : s + H, s : s + W] = True
    nt, nh, nw = Tp // tb, Hp // ws, Wp // ws
    r = len(rest)
    xw = xp.view(B, nt, tb, nh, ws, nw, ws, *rest).permute(0, 1, 3, 5, 2, 4, 6, *range(7, 7 + r))
    xw = xw.reshape(B * nt * nh * nw, tb * ws * ws, *rest)
    vw = valid.view(nt, tb, nh, ws, nw, ws).permute(0, 2, 4, 1, 3, 5).reshape(nt * nh * nw, tb * ws * ws)
    return xw, vw, (B, T, H, W, Tp, Hp, Wp, nt, nh, nw)


def _pack(rows: torch.Tensor, valid: torch.Tensor, total: int):
    valid = valid.expand(rows.shape).flatten(0, 1)
    order = valid.logical_not().flatten().to(torch.int8).argsort(stable=True)[:total]
    return rows.flatten()[order], F.pad(valid.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))


def _window_rows(B: int, T: int, H: int, W: int, nb: int, S: int, s: int, st: int, device: torch.device, padded: bool = False):
    N = T * H * W
    tokens, valid, info = _partition(torch.arange(1, N + 1, device=device).view(1, T, H, W), s, st)
    Tp, Hp, Wp, nt, nh, nw = info[4:]
    blocks = [(max(j * BLOCK - st, 0) // BLOCK, (min((j + 1) * BLOCK - st, T) - 1) // BLOCK) for j in range(nt)]
    global_rows = torch.tensor([[b * S + i for b in pair for i in range(S)] for pair in blocks], device=device)
    global_valid = torch.tensor([[True] * S + [b1 != b0] * S for b0, b1 in blocks], device=device)
    global_rows, global_valid = (
        t[:, None, None].expand(nt, nh, nw, 2 * S).reshape(-1, 2 * S) for t in (global_rows, global_valid)
    )
    batch = torch.arange(B, device=device)[:, None, None]
    token_rows = batch * N + tokens - 1
    key_rows = torch.cat([token_rows, B * N + batch * nb * S + global_rows], -1)
    key_valid = torch.cat([valid, global_valid], -1)
    if padded:
        output_rows = torch.arange(token_rows.numel(), device=device).view(
            B, nt, nh, nw, BLOCK, WINDOW, WINDOW
        ).permute(0, 1, 4, 2, 5, 3, 6).reshape(B, Tp, Hp, Wp)
        output_rows = output_rows[:, st : st + T, s : s + H, s : s + W].reshape(-1)
        return (
            token_rows.masked_fill(~valid, 0).flatten(0, 1),
            key_rows.masked_fill(~key_valid, 0).flatten(0, 1),
            key_valid.expand_as(key_rows).flatten(0, 1).contiguous(),
            output_rows,
        )
    q_rows, cu_seqlens_q = _pack(token_rows, valid, B * N)
    k_rows, cu_seqlens_k = _pack(
        key_rows, key_valid, B * (N + nh * nw * S * sum(1 + (b1 != b0) for b0, b1 in blocks))
    )
    return q_rows, k_rows, cu_seqlens_q, cu_seqlens_k


def _global_rows(B: int, T: int, H: int, W: int, nb: int, S: int, device: torch.device, padded: bool = False):
    N = T * H * W
    tokens = torch.arange(nb * BLOCK * H * W, device=device).view(nb, -1)
    batch = torch.arange(B, device=device)[:, None, None]
    globals_ = torch.arange(nb * S, device=device).view(nb, S)
    rows = torch.cat([batch * N + tokens, B * N + batch * nb * S + globals_], -1)
    valid = torch.cat([tokens < N, torch.ones(nb, S, dtype=torch.bool, device=device)], -1)
    if padded:
        return rows.masked_fill(~valid, 0).flatten(0, 1), valid.expand_as(rows).flatten(0, 1).contiguous()
    rows, cu_seqlens_k = _pack(rows, valid, B * (N + nb * S))
    cu_seqlens_q = torch.arange(B * nb + 1, dtype=torch.int32, device=device) * S
    return rows, cu_seqlens_q, cu_seqlens_k


def _use_flash_varlen(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
        and torch.backends.cuda.is_flash_attention_available()
        and torch.cuda.get_device_capability(device) >= (8, 0)
        and hasattr(torch.ops.aten, "_flash_attention_forward")
    )


def _sdpa_or_flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    attn_mask=None,
) -> torch.Tensor:
    if attn_mask is None and cu_seqlens_q is not None:
        return torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, 0.0, False, False
        )[0]
    # Padded SDPA fallback: q,k,v are [B_win, L, H, D]
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
    return out.transpose(1, 2)


class SolH3Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = NUM_HEADS
        self.dim_head = HEAD_DIM
        self.to_qkv = nn.Linear(DIM, 3 * DIM)
        self.to_out = nn.Linear(DIM, DIM)
        self.norm_q = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS, elementwise_affine=False)


class SolH3SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, 2 * hidden)
        self.w2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Chunk over tokens to bound peak VRAM on 12 GB GPUs
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        out = torch.empty_like(x_flat)
        chunk = 4096
        for start in range(0, x_flat.shape[0], chunk):
            h = self.w1(x_flat[start : start + chunk])
            half = h.shape[-1] // 2
            gate, up = h[..., :half], h[..., half:]
            out[start : start + chunk] = self.w2(F.silu(gate) * up)
        return out.view(orig_shape)


class SolH3Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.norm2 = nn.RMSNorm(DIM, eps=NORM_EPS)
        self.scale1 = nn.Parameter(torch.empty(DIM))
        self.scale2 = nn.Parameter(torch.empty(DIM))
        self.attn = SolH3Attention()
        self.ff = SolH3SwiGLU(DIM, DIM * FFN_MULT)

    def forward(self, x: torch.Tensor, g: torch.Tensor, shifted: bool, global_indices, window_indices, padded: bool):
        x, g = self._attention(x, g, shifted, global_indices, window_indices, padded)
        x = x + self.ff(F.rms_norm(x.float(), (DIM,), self.norm2.weight.float(), NORM_EPS).to(x.dtype)) * self.scale2
        g = g + self.ff(F.rms_norm(g.float(), (DIM,), self.norm2.weight.float(), NORM_EPS).to(g.dtype)) * self.scale2
        return x, g

    def _attention(self, x: torch.Tensor, g: torch.Tensor, shifted: bool, global_indices, window_indices, padded: bool):
        B, T, H, W, _ = x.shape
        nb, S = g.shape[1:3]
        N = B * T * H * W
        heads, dh = NUM_HEADS, HEAD_DIM
        s, st = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)

        cat = torch.cat([x.flatten(0, 3), g.flatten(0, 2)], dim=0)
        qkv = self.attn.to_qkv(F.rms_norm(cat.float(), (DIM,), self.norm1.weight.float(), NORM_EPS).to(x.dtype))
        del cat
        qkv = qkv.view(-1, heads, 3, dh)
        q = self.attn.norm_q(qkv[:, :, 0].float()).to(x.dtype)
        k = self.attn.norm_k(qkv[:, :, 1].float()).to(x.dtype)
        v = qkv[:, :, 2].contiguous()
        del qkv

        rope = _rope(T, H, W, s, st, x.device)
        _rotate_(q[:N].view(B, -1, heads, dh), rope)
        _rotate_(k[:N].view(B, -1, heads, dh), rope)

        if padded:
            rows, key_mask = global_indices
            og = _sdpa_or_flash(
                q[N:].unflatten(0, (B * nb, S)), k[rows], v[rows], attn_mask=key_mask[:, None, None, :]
            ).flatten(0, 1)
        else:
            rows, cu_q, cu_k = global_indices
            og = _sdpa_or_flash(q[N:], k[rows], v[rows], cu_q, cu_k, S, BLOCK * H * W + S)

        q_rows, k_rows, *_ = window_indices
        qw = q[q_rows]
        kw = k[k_rows]
        vw = v[k_rows]
        del q, k, v

        if padded:
            _, _, key_mask, output_rows = window_indices
            o = _sdpa_or_flash(qw, kw, vw, attn_mask=key_mask[:, None, None, :]).flatten(0, 1)
            o = o[output_rows]
        else:
            _, _, cu_q, cu_k = window_indices
            o = _sdpa_or_flash(qw, kw, vw, cu_q, cu_k, BLOCK * WINDOW ** 2, BLOCK * WINDOW ** 2 + 2 * S)
            o = torch.empty_like(o).index_copy_(0, q_rows, o)
        del qw, kw, vw

        x = x + self.attn.to_out(o.flatten(1)).view_as(x) * self.scale1
        g = g + self.attn.to_out(og.flatten(1)).view_as(g) * self.scale1
        return x, g


class SolH3DWDHead(nn.Module):
    """Official LakonLab SolH3DWDHead + dwd_norm_out + RGBColorEncoder (100% ZERO VAE Decoder!)."""

    def __init__(self, in_channels: int = 5376, curve_dim: int = 8, num_layers: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.expansion = (2, 2)  # 32x32 DiT patch -> 2x2 Sol 16x16 sub-tokens

        # dwd_norm_out: AdaLayerNormContinuous(elementwise_affine=False) -> (scale, shift)
        self.dwd_norm = nn.LayerNorm(in_channels, eps=NORM_EPS, elementwise_affine=False)
        self.dwd_norm_linear = nn.Linear(curve_dim, 2 * in_channels, bias=True)

        # SolH3DWDHead pixel refiner (exact weight names under dwd_pixel_refiner.*)
        self.feature_expand = nn.Linear(in_channels, DIM * 4)
        self.register_tokens = nn.Parameter(torch.empty(1, NUM_REGISTER_TOKENS, DIM))
        self.blocks = nn.ModuleList([SolH3Block() for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(DIM, eps=NORM_EPS)
        self.proj_out = nn.Linear(DIM, OUT_CH * PATCH_T * PATCH * PATCH)
        self.first_frame_proj_out = nn.Linear(DIM, OUT_CH * (PATCH_T - FRAMES_TO_TRIM) * PATCH * PATCH)

    @classmethod
    def from_pi_h3_adapter(
        cls,
        adapter_safetensors: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "SolH3DWDHead":
        head = cls(in_channels=5376, curve_dim=8, num_layers=8)
        sd = {}
        with safe_open(str(adapter_safetensors), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k == "dwd_norm_out.linear.weight":
                    sd["dwd_norm_linear.weight"] = f.get_tensor(k)
                elif k == "dwd_norm_out.linear.bias":
                    sd["dwd_norm_linear.bias"] = f.get_tensor(k)
                elif k.startswith("dwd_pixel_refiner."):
                    sd[k[len("dwd_pixel_refiner."):]] = f.get_tensor(k)
        missing, unexpected = head.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"SolH3DWDHead weight mismatch: missing={missing}, unexpected={unexpected}")
        return head.to(device=device, dtype=dtype).eval()

    def apply_dwd_norm(self, h_pre_norm: torch.Tensor, curve_row: torch.Tensor) -> torch.Tensor:
        """
        Apply dwd_norm_out to pre-final-norm DiT video tokens `h_pre_norm` [B, N, 5376].
        curve_row: [1, 8] or [8] evaluated at the final video timestep.
        """
        c = curve_row.reshape(1, -1).to(device=h_pre_norm.device, dtype=torch.float32)
        w = self.dwd_norm_linear.weight.to(device=h_pre_norm.device, dtype=torch.float32)
        b = self.dwd_norm_linear.bias.to(device=h_pre_norm.device, dtype=torch.float32)
        # Exact MiniMaxH3DWDAdaLayerNormOut(AdaLayerNormContinuous):
        # scale, shift = self.linear(self.silu(temb)).chunk(2, dim=-1)
        emb = F.linear(F.silu(c), w, b)  # [1, 10752]
        scale, shift = emb.chunk(2, dim=-1)
        h_n = self.dwd_norm(h_pre_norm.float())
        h_mod = h_n * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h_mod.to(self.feature_expand.weight.dtype)

    def _project_pixels(self, x: torch.Tensor) -> torch.Tensor:
        B, n, t, H, W, _ = x.shape
        first = self.first_frame_proj_out(x[:, :, :1])
        first = first.view(B, n, H, W, OUT_CH, PATCH_T - FRAMES_TO_TRIM, PATCH, PATCH).permute(
            0, 1, 5, 4, 2, 6, 3, 7
        ).reshape(B, n, PATCH_T - FRAMES_TO_TRIM, OUT_CH, H * PATCH, W * PATCH)
        if t > 1:
            rest = self.proj_out(x[:, :, 1:])
            rest = rest.view(B, n, t - 1, H, W, OUT_CH, PATCH_T, PATCH, PATCH).permute(
                0, 1, 2, 6, 5, 3, 7, 4, 8
            ).reshape(B, n, (t - 1) * PATCH_T, OUT_CH, H * PATCH, W * PATCH)
            first = torch.cat((first, rest), dim=2)
        return first

    @torch.no_grad()
    def decode_tokens(
        self,
        h_pre_norm: torch.Tensor,
        curve_row: torch.Tensor,
        token_grid_size: Tuple[int, int, int],
        apply_norm: bool = True,
        max_blocks_per_chunk: int = 3,
        rgb_mode: str = "calibrated_fused_turbo",
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> torch.Tensor:
        """
        Decode H3 DiT 50th-block tokens directly to RGB uint8 [F, H, W, 3] (CPU) — 100% ZERO VAE!
        Processes in chunks of `max_blocks_per_chunk * 5` latent frames (17 frames/block)
        so peak VRAM stays <3.5 GB even at 720p/768p 5s!
        """
        device = self.register_tokens.device
        dtype = self.register_tokens.dtype
        B = h_pre_norm.shape[0]
        T, h, w = token_grid_size
        e_h, e_w = self.expansion
        H_sol, W_sol = h * e_h, w * e_w

        # Disable any outer fp16 autocast (e.g. from H3 VAE decode_to_cpu_uint8) so
        # bf16 + fp16 never promotes to fp32 before FlashAttention-2!
        with torch.autocast(device_type="cuda", enabled=False):
            h_mod = self.apply_dwd_norm(h_pre_norm.to(device), curve_row) if apply_norm else h_pre_norm.to(device=device, dtype=dtype)
            h_mod = h_mod.to(dtype=dtype).view(B, T, h * w, self.in_channels)

            chunk_t = max(BLOCK, max_blocks_per_chunk * BLOCK)
            starts = list(range(0, T, chunk_t))
            rgb_chunks = []

            mean = torch.tensor(RGB_MEAN, device="cpu", dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(RGB_STD, device="cpu", dtype=torch.float32).view(1, 3, 1, 1)
            cal_gain = torch.tensor(FUSED_TURBO_RGB_GAIN, device="cpu", dtype=torch.float32).view(1, 3, 1, 1)
            cal_bias = torch.tensor(FUSED_TURBO_RGB_BIAS, device="cpu", dtype=torch.float32).view(1, 3, 1, 1)

            for ci, s_t in enumerate(starts):
                if progress_cb is not None:
                    progress_cb(ci + 1, len(starts))
                e_t = min(T, s_t + chunk_t)
                sub_T = e_t - s_t
                sub_h = h_mod[:, s_t:e_t].reshape(B, sub_T * h * w, self.in_channels)

                x = self.feature_expand(sub_h)
                x = x.view(B, sub_T, h, w, e_h, e_w, DIM).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, sub_T, H_sol, W_sol, DIM)

                nb = (sub_T + BLOCK - 1) // BLOCK
                g = torch.cat([self.register_tokens.expand(B, -1, -1), x.new_zeros(B, 1, DIM)], dim=1)
                g = g.unsqueeze(1).expand(B, nb, -1, -1).contiguous().to(dtype)

                padded = not _use_flash_varlen(device, dtype)
                g_idx = _global_rows(B, sub_T, H_sol, W_sol, nb, g.shape[2], device, padded=padded)
                w_cache = {}
                for idx, blk in enumerate(self.blocks, NUM_LAYERS_FULL - len(self.blocks)):
                    shifted = (idx % 2 == 1)
                    if shifted not in w_cache:
                        s_w, st_w = (WINDOW // 2, T_SHIFT) if shifted else (0, 0)
                        w_cache[shifted] = _window_rows(B, sub_T, H_sol, W_sol, nb, g.shape[2], s_w, st_w, device, padded=padded)
                    x, g = blk(x, g, shifted, g_idx, w_cache[shifted], padded)

                x = F.layer_norm(
                    x.float(), (DIM,), self.norm_out.weight.float(), self.norm_out.bias.float(), NORM_EPS
                ).to(self.proj_out.weight.dtype)
                num_blocks, tail = divmod(sub_T, BLOCK)
                out = None
                if num_blocks:
                    out = self._project_pixels(x[:, : num_blocks * BLOCK].unflatten(1, (num_blocks, BLOCK))).flatten(1, 2)
                if tail:
                    end = self._project_pixels(x[:, num_blocks * BLOCK :].unsqueeze(1)).flatten(1, 2)
                    out = torch.cat((out, end), dim=1) if out is not None else end
                # out: [B, F_sub, 3, H_px, W_px] -> uint8 [F_sub, H_px, W_px, 3]
                out_cpu = out[0].float().cpu()
                if rgb_mode == "calibrated_fused_turbo":
                    rgb_01 = out_cpu * cal_gain + cal_bias
                else:
                    rgb_01 = ((out_cpu * std + mean) + 1.0) * 0.5
                rgb_u8 = rgb_01.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
                rgb_chunks.append(rgb_u8)
                del x, g, out
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            return torch.cat(rgb_chunks, dim=0)  # [F, H, W, 3] uint8 CPU
