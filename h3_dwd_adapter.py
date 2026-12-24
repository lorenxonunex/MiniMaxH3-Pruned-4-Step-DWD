"""
MiniMax-H3 Pruned DWD Token Capture Hook & Reversible pi-H3 Adapter Overlay
(compatible with MMGP Profile 4 + INT8 ConvRot on RTX 3060 12 GB).

Supports three live-switchable modes on the same loaded H3 Pruned 20B transformer:
  - head_only   : Keep H3 Fused Turbo8 Pruned DiT untouched; decode captured 50th-block
                  video tokens `h` directly via official `SolH3DWDHead` (0% VAE Decoder!).
  - pi_h3_4step : Activate full 3.6 GB official `pi_h3_4step_dwd_adapter` (LoRA rank 64
                  across all 50 blocks + AdaLN + norm_out/proj_out + `SolH3DWDHead`).
  - pi_h3_2step : Activate full 3.6 GB official `pi_h3_2step_dwd_adapter` (2 steps, 0% VAE!).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


# ---------------------------------------------------------------------------
# 1. Exact Pre-Final-Layer Token Capture on MiniMaxH3Transformer
# ---------------------------------------------------------------------------

def attach_h3_dwd_token_capture(transformer: nn.Module) -> Dict[str, Any]:
    """
    Wrap `transformer.forward` and `transformer.final_layer.forward` so on every DiT call
    we capture the exact 50th-block video tokens `h_pre_norm` [B, N_vid, 5376] and
    8-d timestep `curve_row` [1, 8] right BEFORE `final_layer` normalizes/modulates them!
    """
    state: Optional[Dict[str, Any]] = getattr(transformer, "_h3_dwd_capture", None)
    if state is not None:
        return state

    state = {
        "enabled": False,
        "h_pre_norm": None,      # CPU fp16 [1, N_gen_vid, 5376]
        "curve_row": None,       # CPU fp32 [1, 8]
        "call_count": 0,
        "_cur_video_indices": None,
        "_cur_cond_rows": 0,
        "_cur_target_inverse": None,
    }

    orig_fwd = transformer.forward
    orig_final_fwd = transformer.final_layer.forward

    def wrapped_fwd(*args, **kwargs):
        if state["enabled"]:
            # Extract video_indices, condition_video_rows, target_video_inverse_order from kwargs
            vid_idx = kwargs.get("video_indices")
            cond_rows = int(kwargs.get("condition_video_rows", 0) or 0)
            tgt_inv = kwargs.get("target_video_inverse_order")
            state["_cur_video_indices"] = vid_idx
            state["_cur_cond_rows"] = cond_rows
            state["_cur_target_inverse"] = tgt_inv
        try:
            return orig_fwd(*args, **kwargs)
        finally:
            state["_cur_video_indices"] = None
            state["_cur_target_inverse"] = None

    def wrapped_final_fwd(hidden_states, curve, timestep_runs):
        if state["enabled"]:
            vid_idx = state.get("_cur_video_indices")
            cond_rows = int(state.get("_cur_cond_rows", 0) or 0)
            tgt_inv = state.get("_cur_target_inverse")
            if vid_idx is not None and vid_idx.numel() > 0:
                idx_dev = vid_idx.to(hidden_states.device)
                h_vid = hidden_states.index_select(1, idx_dev)
                if tgt_inv is not None:
                    inv_dev = tgt_inv.to(hidden_states.device)
                    h_gen = h_vid[:, cond_rows:].index_select(1, inv_dev)
                else:
                    h_gen = h_vid[:, cond_rows:]
                # MUST use bfloat16 (NOT float16!): MiniMax-H3 50-layer residual stream
                # routinely exceeds float16 max (65504), causing inf->NaN->black frames in fp16!
                state["h_pre_norm"] = h_gen.detach().to(device="cpu", dtype=torch.bfloat16)

                # Determine the curve row for the generated video tokens (last generated video index)
                last_vid_pos = int(vid_idx[-1].item())
                ts_idx = 0
                for start, end, val in timestep_runs:
                    if start <= last_vid_pos < end:
                        ts_idx = int(val)
                        break
                state["curve_row"] = curve[ts_idx : ts_idx + 1].detach().to(device="cpu", dtype=torch.float32)
                state["call_count"] += 1
        return orig_final_fwd(hidden_states, curve, timestep_runs)

    transformer.forward = wrapped_fwd
    transformer.final_layer.forward = wrapped_final_fwd
    transformer._h3_dwd_capture = state
    return state


def reset_h3_dwd_capture(transformer: nn.Module, enabled: bool = True) -> None:
    state = attach_h3_dwd_token_capture(transformer)
    state["enabled"] = bool(enabled)
    state["h_pre_norm"] = None
    state["curve_row"] = None
    state["call_count"] = 0


# ---------------------------------------------------------------------------
# 2. Reversible Full pi-H3 Adapter Overlay (LoRA + AdaLN on H3 Pruned INT8)
# ---------------------------------------------------------------------------

class PiH3AdapterController:
    """
    Manages reversible application of LakonLab's `pi_h3_4step_dwd_adapter` /
    `pi_h3_2step_dwd_adapter` onto MMGP-managed `MiniMaxH3Transformer` (50 blocks).
    Uses non-intrusive forward hooks for LoRA (so MMGP INT8 ConvRot parameter
    offloading stays 100% intact!) and cleanly swaps/restores AdaLN + output weights.
    """

    def __init__(self, transformer: nn.Module):
        self.transformer = transformer
        self.active_adapter_path: Optional[Path] = None
        self.active_scale: float = 0.0
        self._handles: List[Any] = []
        self._lora_tensors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._orig_weights: Dict[str, torch.Tensor] = {}
        self._swapped_adaln: bool = False

    def _backup_param(self, key: str, param: nn.Parameter) -> None:
        if key not in self._orig_weights:
            self._orig_weights[key] = param.data.detach().cpu().clone()

    def clear(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self._lora_tensors.clear()

        if self._swapped_adaln:
            with torch.no_grad():
                for bidx, blk in enumerate(self.transformer.blocks):
                    k = f"blocks.{bidx}.adaln_proj.linear.weight"
                    if k in self._orig_weights:
                        blk.adaln_proj.linear.weight.data.copy_(
                            self._orig_weights[k].to(device=blk.adaln_proj.linear.weight.device, dtype=blk.adaln_proj.linear.weight.dtype)
                        )
                fl = self.transformer.final_layer
                for attr, p in (
                    ("fl.adaln.w", fl.adaln_proj.linear.weight),
                    ("fl.adaln.b", fl.adaln_proj.linear.bias),
                    ("fl.norm.w", fl.norm.weight),
                    ("fl.vout.w", fl.video_out.weight),
                    ("fl.vout.b", fl.video_out.bias),
                    ("fl.aout.w", fl.audio_out.weight),
                    ("fl.aout.b", fl.audio_out.bias),
                ):
                    if attr in self._orig_weights and p is not None:
                        p.data.copy_(self._orig_weights[attr].to(device=p.device, dtype=p.dtype))
            self._swapped_adaln = False

        self.active_adapter_path = None
        self.active_scale = 0.0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def apply(
        self,
        adapter_path: Path,
        lora_scale: float = 1.0,
        swap_adaln_and_heads: bool = True,
    ) -> Dict[str, int]:
        """Attach the 349 DiT adaptation tensors from pi-H3 adapter onto MiniMaxH3Transformer."""
        adapter_path = Path(adapter_path)
        if (
            self.active_adapter_path == adapter_path
            and abs(self.active_scale - float(lora_scale)) < 1e-6
            and self._swapped_adaln == bool(swap_adaln_and_heads)
        ):
            return {"loras": len(self._handles), "swapped_adaln": int(self._swapped_adaln)}

        self.clear()
        lora_count = 0
        adaln_count = 0

        with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())

            def _hook_module(mod: nn.Module, name_a: str, name_b: str, swap_fc1_halves: bool = False) -> None:
                nonlocal lora_count
                if name_a not in keys or name_b not in keys:
                    return
                wA = f.get_tensor(name_a).to(dtype=torch.bfloat16).contiguous()
                wB = f.get_tensor(name_b).to(dtype=torch.bfloat16).contiguous()
                if swap_fc1_halves:
                    wB = torch.cat(wB.chunk(2, dim=0)[::-1], dim=0).contiguous()
                scale = float(lora_scale)

                def _fwd_hook(_m, inputs, output):
                    x = inputs[0]
                    dev = x.device
                    a_d = wA.to(device=dev, dtype=x.dtype, non_blocking=True)
                    b_d = wB.to(device=dev, dtype=x.dtype, non_blocking=True)
                    delta = F.linear(F.linear(x, a_d), b_d)
                    return output + delta * scale

                self._handles.append(mod.register_forward_hook(_fwd_hook))
                lora_count += 1

            for bidx, blk in enumerate(self.transformer.blocks):
                _hook_module(
                    blk.attn.out_proj,
                    f"transformer_blocks.{bidx}.attn.to_out.0.lora_A.weight",
                    f"transformer_blocks.{bidx}.attn.to_out.0.lora_B.weight",
                )
                _hook_module(
                    blk.mlp.fc1,
                    f"transformer_blocks.{bidx}.ff.net.0.proj.lora_A.weight",
                    f"transformer_blocks.{bidx}.ff.net.0.proj.lora_B.weight",
                    swap_fc1_halves=True,
                )
                _hook_module(
                    blk.mlp.fc2,
                    f"transformer_blocks.{bidx}.ff.net.2.lora_A.weight",
                    f"transformer_blocks.{bidx}.ff.net.2.lora_B.weight",
                )

                if swap_adaln_and_heads:
                    ak = f"transformer_blocks.{bidx}.adaln_proj.linear.weight"
                    if ak in keys:
                        p = blk.adaln_proj.linear.weight
                        self._backup_param(f"blocks.{bidx}.adaln_proj.linear.weight", p)
                        with torch.no_grad():
                            p.data.copy_(f.get_tensor(ak).to(device=p.device, dtype=p.dtype))
                        adaln_count += 1

            if swap_adaln_and_heads:
                fl = self.transformer.final_layer
                pairs = [
                    ("fl.adaln.w", fl.adaln_proj.linear.weight, "norm_out.linear.weight"),
                    ("fl.adaln.b", fl.adaln_proj.linear.bias, "norm_out.linear.bias"),
                    ("fl.norm.w", fl.norm.weight, "norm_out.norm.weight"),
                    ("fl.vout.w", fl.video_out.weight, "proj_out.weight"),
                    ("fl.vout.b", fl.video_out.bias, "proj_out.bias"),
                    ("fl.aout.w", fl.audio_out.weight, "audio_proj_out.weight"),
                    ("fl.aout.b", fl.audio_out.bias, "audio_proj_out.bias"),
                ]
                for bk, p, sk in pairs:
                    if p is not None and sk in keys:
                        self._backup_param(bk, p)
                        with torch.no_grad():
                            p.data.copy_(f.get_tensor(sk).to(device=p.device, dtype=p.dtype))
                self._swapped_adaln = True

        self.active_adapter_path = adapter_path
        self.active_scale = float(lora_scale)
        return {"loras": lora_count, "adaln_swapped": adaln_count}


# ---------------------------------------------------------------------------
# 3. Video Quality Metrics (PSNR, SSIM, LPIPS, MAE, RMSE, Temporal Flicker)
# ---------------------------------------------------------------------------

def compute_video_metrics(
    pred_fhwc_u8: np.ndarray,
    ref_fhwc_u8: np.ndarray,
    device: str = "cuda",
) -> Dict[str, float]:
    n = min(pred_fhwc_u8.shape[0], ref_fhwc_u8.shape[0])
    h = min(pred_fhwc_u8.shape[1], ref_fhwc_u8.shape[1])
    w = min(pred_fhwc_u8.shape[2], ref_fhwc_u8.shape[2])
    p = pred_fhwc_u8[:n, :h, :w].astype(np.float32) / 255.0
    r = ref_fhwc_u8[:n, :h, :w].astype(np.float32) / 255.0

    diff = p - r
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(max(mse, 1e-12))
    mae = float(np.mean(np.abs(diff)))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))

    # Mean SSIM on sampled frames
    sample_idx = np.linspace(0, n - 1, min(16, n)).astype(int)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_vals = []
    for idx in sample_idx:
        pt = torch.from_numpy(p[idx]).permute(2, 0, 1).unsqueeze(0)
        rt = torch.from_numpy(r[idx]).permute(2, 0, 1).unsqueeze(0)
        mu_p = F.avg_pool2d(pt, 11, 1, 5)
        mu_r = F.avg_pool2d(rt, 11, 1, 5)
        sig_p = F.avg_pool2d(pt * pt, 11, 1, 5) - mu_p * mu_p
        sig_r = F.avg_pool2d(rt * rt, 11, 1, 5) - mu_r * mu_r
        sig_pr = F.avg_pool2d(pt * rt, 11, 1, 5) - mu_p * mu_r
        ssim_map = ((2 * mu_p * mu_r + c1) * (2 * sig_pr + c2)) / (
            (mu_p * mu_p + mu_r * mu_r + c1) * (sig_p + sig_r + c2) + 1e-8
        )
        ssim_vals.append(float(ssim_map.mean().item()))
    ssim = float(np.mean(ssim_vals))

    # Temporal diff & flicker
    if n > 1:
        dp = np.diff(p, axis=0)
        dr = np.diff(r, axis=0)
        temp_diff_mae = float(np.mean(np.abs(dp - dr)))
        flicker_pred = float(np.mean(np.abs(dp)))
        flicker_ref = float(np.mean(np.abs(dr)))
    else:
        temp_diff_mae = flicker_pred = flicker_ref = 0.0

    # AlexNet LPIPS on sampled frames
    lpips_val = 0.0
    try:
        import lpips as lpips_lib
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        fn = lpips_lib.LPIPS(net="alex", verbose=False).to(dev).eval()
        vals = []
        with torch.no_grad():
            for idx in sample_idx[:10]:
                pt = torch.from_numpy(p[idx]).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
                rt = torch.from_numpy(r[idx]).permute(2, 0, 1).unsqueeze(0).to(dev) * 2.0 - 1.0
                vals.append(float(fn(pt, rt).mean().item()))
        lpips_val = float(np.mean(vals))
        del fn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        lpips_val = -1.0

    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(ssim, 4),
        "lpips": round(lpips_val, 4),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "temporal_diff_mae": round(temp_diff_mae, 5),
        "flicker_pred": round(flicker_pred, 5),
        "flicker_ref": round(flicker_ref, 5),
    }
