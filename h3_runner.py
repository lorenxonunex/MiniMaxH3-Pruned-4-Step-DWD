"""
Real MiniMax-H3 Pruned 20B INT8 ConvRot + Official pi-H3 DWD (`SolH3DWDHead`) Runner.

Features:
  - Loads MiniMax-H3 Pruned INT8 ConvRot + Qwen3-VL 32B NVFP4/AWQ with MMGP Profile 4
    (`pinnedMemory=False`, safe on RTX 3060 12 GB!).
  - Supports 4 decode / pipeline modes:
      * dwd_only   : 100% WITHOUT Video VAE Decoder (decodes 50th-block `h` tokens directly
                     with official LakonLab `SolH3DWDHead`, ~1.18 GB fp16!)
      * ab_compare : Single DiT run, decodes BOTH H3 Native Video VAE and `SolH3DWDHead`
                     (0% VAE), computes exact PSNR/SSIM/LPIPS/Speedup/Flicker & side-by-side MP4!
      * vae_native : Pure baseline H3 Native Video VAE (`minimax_h3_video_vae_int8_convrot`).
  - Supports 3 adapter configurations on the same loaded H3 Pruned transformer:
      * head_only   : H3 Fused Turbo 4-Step DiT untouched + `SolH3DWDHead` (0% VAE)
      * pi_h3_4step : Full 3.6 GB `pi_h3_4step_dwd_adapter` (50-block LoRA + AdaLN + `SolH3DWDHead`)
      * pi_h3_2step : Full 3.6 GB `pi_h3_2step_dwd_adapter` (2 steps, 0% VAE)
  - Optional post-DWD NVIDIA RTX Video Super Resolution (`1.25x / 1.5x / 2.0x` ULTRA).
  - Live step-by-step SSE telemetry, synced H3 audio, and structured `logs/benchmarks.jsonl`.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw
import torch

from config import (
    BENCHMARKS_JSONL,
    FEYMAN_ENGINE_APP,
    FFMPEG_WRAPPER,
    FFPROBE_WRAPPER,
    H3_DEFAULTS_JSON,
    H3_PRUNED_CKPT,
    H3_TEXT_ENCODER_AWQ,
    H3_TEXT_ENCODER_GGUF,
    OUTPUTS_DIR,
    PI_H3_2STEP_ADAPTER,
    PI_H3_4STEP_ADAPTER,
    PREVIEWS_DIR,
    RTX_VSR_PYTHON,
    RTX_VSR_WORKER,
    RUNS_LOG,
    SHARED_CKPTS_DIR,
)
from h3_dwd_adapter import (
    PiH3AdapterController,
    attach_h3_dwd_token_capture,
    compute_video_metrics,
    reset_h3_dwd_capture,
)
from h3_sol_dwd import SolH3DWDHead

if str(FEYMAN_ENGINE_APP) not in sys.path:
    sys.path.insert(0, str(FEYMAN_ENGINE_APP))


def _append_run_log(line: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] {line}"
    print(msg, flush=True)
    with open(RUNS_LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _append_benchmark(record: Dict[str, Any]) -> None:
    with open(BENCHMARKS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _gpu_stats() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"vram_used_gb": 0.0, "vram_peak_gb": 0.0, "vram_total_gb": 0.0}
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return {
        "vram_used_gb": round(max(alloc, reserved), 2),
        "vram_peak_gb": round(peak, 2),
        "vram_total_gb": round(total, 2),
    }


def _get_ffmpeg_exe() -> str:
    if FFMPEG_WRAPPER.is_file():
        return str(FFMPEG_WRAPPER)
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _save_mp4(
    frames_fhwc_u8: np.ndarray,
    out_path: Path,
    fps: float = 24.0,
    audio_np: Optional[np.ndarray] = None,
    audio_sr: int = 24000,
) -> Path:
    f_cnt, h, w, _ = frames_fhwc_u8.shape
    ffmpeg = _get_ffmpeg_exe()
    wav_tmp = None
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "pipe:0",
    ]
    if audio_np is not None and np.size(audio_np) > 0:
        arr = np.asarray(audio_np, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr[0] if arr.shape[0] <= 2 else arr[:, 0]
        arr = np.clip(arr, -1.0, 1.0)
        pcm = (arr * 32767.0).astype(np.int16)
        fd, wav_tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(wav_tmp, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(audio_sr))
            wf.writeframes(pcm.tobytes())
        cmd += ["-i", wav_tmp, "-c:a", "aac", "-b:a", "192k", "-shortest"]

    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    raw_bytes = np.ascontiguousarray(frames_fhwc_u8).tobytes()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _, stderr = proc.communicate(input=raw_bytes)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr.decode('utf-8', 'ignore')[-400:]}")
    finally:
        if wav_tmp and os.path.exists(wav_tmp):
            os.remove(wav_tmp)
    return out_path


def _make_side_by_side_mp4(
    left_fhwc_u8: np.ndarray,
    right_fhwc_u8: np.ndarray,
    out_path: Path,
    left_label: str,
    right_label: str,
    fps: float = 24.0,
    audio_np: Optional[np.ndarray] = None,
    audio_sr: int = 24000,
) -> Path:
    n = min(left_fhwc_u8.shape[0], right_fhwc_u8.shape[0])
    h = min(left_fhwc_u8.shape[1], right_fhwc_u8.shape[1])
    w = min(left_fhwc_u8.shape[2], right_fhwc_u8.shape[2])
    scale = min(1.0, 640.0 / max(w, 1))
    sw = max(2, int(round(w * scale)) // 2 * 2)
    sh = max(2, int(round(h * scale)) // 2 * 2)

    out_frames = np.empty((n, sh, sw * 2 + 4, 3), dtype=np.uint8)
    for i in range(n):
        im_l = Image.fromarray(left_fhwc_u8[i, :h, :w]).resize((sw, sh), Image.Resampling.BILINEAR)
        im_r = Image.fromarray(right_fhwc_u8[i, :h, :w]).resize((sw, sh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (sw * 2 + 4, sh), (15, 23, 42))
        canvas.paste(im_l, (0, 0))
        canvas.paste(im_r, (sw + 4, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([8, 8, 250, 30], fill=(15, 23, 42))
        draw.text((14, 13), left_label, fill=(248, 250, 252))
        draw.rectangle([sw + 12, 8, sw + 275, 30], fill=(6, 95, 70))
        draw.text((sw + 18, 13), right_label, fill=(236, 253, 245))
        out_frames[i] = np.asarray(canvas, dtype=np.uint8)

    return _save_mp4(out_frames, out_path, fps=fps, audio_np=audio_np, audio_sr=audio_sr)


def _cthw_u8_to_fhwc_u8(video_tensor: torch.Tensor) -> np.ndarray:
    v = video_tensor.detach().cpu()
    if v.dim() == 5:
        v = v[0]
    if v.dim() == 4 and v.shape[0] == 3 and v.shape[-1] != 3:
        v = v.permute(1, 2, 3, 0).contiguous()
    if v.dtype == torch.uint8:
        return v.numpy()
    vf = v.float()
    if vf.min() < -0.05:
        vf = (vf + 1.0) * 0.5
    return (vf.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)


class MiniMaxH3DWDRunner:
    """Manages MiniMax-H3 Pruned 20B INT8 ConvRot + Official SolH3DWDHead."""

    def __init__(self) -> None:
        self.model = None
        self.pipe = None
        self.offload_obj = None
        self.adapter_ctrl: Optional[PiH3AdapterController] = None
        self.sol_head: Optional[SolH3DWDHead] = None
        self.sol_head_source: Optional[Path] = None
        self._quant_registered: bool = False

    def unload(self) -> None:
        if self.adapter_ctrl is not None:
            try:
                self.adapter_ctrl.clear()
            except Exception:
                pass
            self.adapter_ctrl = None
        if self.offload_obj is not None:
            try:
                self.offload_obj.release()
            except Exception:
                pass
            self.offload_obj = None
        self.model = None
        self.pipe = None
        self.sol_head = None
        self.sol_head_source = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def ensure_sol_head_loaded(self, adapter_path: Path) -> None:
        adapter_path = Path(adapter_path)
        if self.sol_head is not None and self.sol_head_source == adapter_path:
            return
        self.sol_head = SolH3DWDHead.from_pi_h3_adapter(adapter_path, device="cpu", dtype=torch.bfloat16)
        self.sol_head_source = adapter_path

    def ensure_h3_loaded(
        self,
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> float:
        if self.model is not None:
            return 0.0

        t0 = time.perf_counter()
        if emit:
            emit({
                "stage": "loading",
                "progress_pct": 2,
                "message": "Cargando MiniMax-H3 Pruned 20B INT8 ConvRot + Qwen3-VL 32B (MMGP Profile 4)...",
            })
        _append_run_log("Loading MiniMax-H3 Pruned 20B INT8 ConvRot with MMGP Profile 4...")

        from shared.utils import files_locator as fl
        from shared.kernels import int8_backend
        from mmgp import offload, quant_router
        from models.minimax_h3.minimax_h3_handler import family_handler as h3_handler

        if not self._quant_registered:
            try:
                quant_router.unregister_handler(".fp8_quanto_bridge")
            except Exception:
                pass
            for _qh in (
                "shared.qtypes.scaled_fp8",
                "shared.qtypes.nvfp4",
                "shared.qtypes.nunchaku_int4",
                "shared.qtypes.nunchaku_fp4",
                "shared.qtypes.int8_convrot",
                "shared.qtypes.asym_w4a8_int8",
                "shared.qtypes.gguf",
            ):
                try:
                    quant_router.register_handler(_qh)
                except Exception:
                    pass
            try:
                int8_backend.configure("triton", 1)
            except Exception:
                pass
            self._quant_registered = True

        fl.set_checkpoints_paths([str(SHARED_CKPTS_DIR)])
        model_def = json.loads(H3_DEFAULTS_JSON.read_text(encoding="utf-8")).get("model", {})

        with torch.no_grad():
            self.model, raw_pipe = h3_handler.load_model(
                model_filename=str(H3_PRUNED_CKPT),
                model_type="minimax_h3_fused_turbo",
                base_model_type="minimax_h3",
                model_def=model_def,
                dtype=torch.bfloat16,
                text_encoder_filename=str(H3_TEXT_ENCODER_AWQ),
                minimax_h3_text_encoder="nvfp4_awq",
            )
            self.pipe = raw_pipe["pipe"] if (isinstance(raw_pipe, dict) and "pipe" in raw_pipe) else raw_pipe

        self.offload_obj = offload.profile(
            self.pipe,
            profile_no=4,
            quantizeTransformer=False,
            convertWeightsFloatTo=torch.bfloat16,
            budgets={"transformer": 7000, "text_encoder": 3500, "*": 3000},
            pinnedMemory=False,
            verboseLevel=1,
        )
        attach_h3_dwd_token_capture(self.model.transformer)
        self.adapter_ctrl = PiH3AdapterController(self.model.transformer)

        load_s = time.perf_counter() - t0
        _append_run_log(f"MiniMax-H3 Pruned loaded in {load_s:.2f}s ({_gpu_stats()})")
        if emit:
            emit({
                "stage": "loading",
                "progress_pct": 8,
                "elapsed_s": round(load_s, 2),
                "message": f"MiniMax-H3 Pruned 20B listo en {load_s:.1f}s.",
                **_gpu_stats(),
            })
        return load_s

    def generate(
        self,
        prompt: str,
        decode_mode: str = "ab_compare",      # ab_compare | dwd_only | vae_native
        adapter_mode: str = "head_only",      # head_only | pi_h3_4step | pi_h3_2step
        width: int = 864,
        height: int = 480,
        num_frames: int = 85,                 # 51 (2.1s) | 85 (3.5s) | 119 (5.0s) = exact 17-frame blocks!
        sampling_steps: int = 4,
        fps: float = 24.0,
        seed: int = 42,
        rtx_vsr_scale: float = 0.0,
        rtx_vsr_quality: str = "ULTRA",
        tag: str = "",
        emit: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        # Align resolution to multiples of 32 (required by H3 patch 2x2 * VAE 16x = 32px)
        width = max(256, (int(width) // 32) * 32)
        height = max(256, (int(height) // 32) * 32)
        # Align frames to MiniMax-H3 native 5-15s Sol-H3 formula: 17 * k + 5 (124f = 5.17s, 141f = 5.88s, 192f = 8.0s)
        k_blk = max(7, int(round((int(num_frames) - 5) / 17.0)))
        num_frames = 17 * k_blk + 5
        duration_s = round(num_frames / float(fps), 2)

        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        if tag:
            safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:36]
            run_id = f"{run_id}_{safe_tag}"

        def send(ev: Dict[str, Any]) -> None:
            ev.setdefault("run_id", run_id)
            ev.setdefault("ts", time.time())
            if emit:
                emit(ev)

        adapter_path = PI_H3_2STEP_ADAPTER if adapter_mode == "pi_h3_2step" else PI_H3_4STEP_ADAPTER
        if decode_mode in ("dwd_only", "ab_compare"):
            self.ensure_sol_head_loaded(adapter_path)

        load_s = self.ensure_h3_loaded(emit=send)

        # Configure reversible pi-H3 adapter on H3 Pruned transformer
        if adapter_mode in ("pi_h3_4step", "pi_h3_2step") and decode_mode != "vae_native":
            send({
                "stage": "loading",
                "progress_pct": 9,
                "message": f"Aplicando adaptador oficial {adapter_mode} (349 tensores LoRA + AdaLN) sobre H3 Pruned...",
            })
            ad_info = self.adapter_ctrl.apply(adapter_path, lora_scale=1.0, swap_adaln_and_heads=True)
            _append_run_log(f"[{run_id}] Applied {adapter_mode}: {ad_info}")
        else:
            self.adapter_ctrl.clear()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_run_start = time.perf_counter()
        stage_times: Dict[str, float] = {"model_load_s": round(load_s, 3)}
        step_trace: List[Dict[str, Any]] = []

        reset_h3_dwd_capture(self.model.transformer, enabled=(decode_mode in ("dwd_only", "ab_compare")))

        tracker: Dict[str, Any] = {
            "total_steps": int(sampling_steps),
            "dit_start": None,
            "last_step_ts": time.perf_counter(),
            "vae_decode_s": 0.0,
            "dwd_decode_s": 0.0,
            "vae_video_fhwc": None,
            "dwd_video_fhwc": None,
            "grid": None,
        }

        send({
            "stage": "text_encode",
            "progress_pct": 10,
            "message": f"Codificando prompt con Qwen3-VL 32B ({width}×{height}, {num_frames}f = {duration_s}s, {sampling_steps} pasos)...",
            **_gpu_stats(),
        })
        _append_run_log(
            f"[{run_id}] START mode={decode_mode} adapter={adapter_mode} res={width}x{height} frames={num_frames} steps={sampling_steps} seed={seed}"
        )

        def step_callback(step_idx, preview_img=None, is_reset=False, override_num_inference_steps=None, **kw):
            now = time.perf_counter()
            if is_reset or step_idx < 0:
                if override_num_inference_steps is not None:
                    tracker["total_steps"] = int(override_num_inference_steps)
                stage_times["text_encode_s"] = round(now - t_run_start, 3)
                tracker["dit_start"] = now
                tracker["last_step_ts"] = now
                send({
                    "stage": "dit",
                    "step": 0,
                    "total_steps": tracker["total_steps"],
                    "progress_pct": 22,
                    "stage_times": dict(stage_times),
                    "message": f"Qwen3-VL listo ({stage_times['text_encode_s']:.1f}s). Iniciando H3 Pruned DiT ({tracker['total_steps']} pasos)...",
                    **_gpu_stats(),
                })
                return

            dt_step = now - tracker["last_step_ts"]
            tracker["last_step_ts"] = now
            cur_step = int(step_idx) + 1
            tot_steps = max(int(tracker["total_steps"]), cur_step)
            pct = 22 + int(56 * (cur_step / tot_steps))

            preview_url = None
            if preview_img is not None:
                try:
                    prev_file = PREVIEWS_DIR / f"{run_id}_s{cur_step}.png"
                    if isinstance(preview_img, Image.Image):
                        preview_img.save(str(prev_file))
                        preview_url = f"/previews/{prev_file.name}"
                    elif torch.is_tensor(preview_img):
                        arr = _cthw_u8_to_fhwc_u8(preview_img)
                        mid = arr[arr.shape[0] // 2] if arr.ndim == 4 else arr
                        Image.fromarray(mid).save(str(prev_file))
                        preview_url = f"/previews/{prev_file.name}"
                except Exception:
                    pass

            if cur_step >= tot_steps and tracker["dit_start"] is not None:
                stage_times["dit_total_s"] = round(now - tracker["dit_start"], 3)

            step_info = {
                "stage": "dit",
                "step": cur_step,
                "total_steps": tot_steps,
                "step_s": round(dt_step, 3),
                "elapsed_s": round(now - t_run_start, 2),
                "progress_pct": pct,
                "preview_url": preview_url,
                "stage_times": dict(stage_times),
                "message": f"MiniMax-H3 Pruned DiT paso {cur_step}/{tot_steps} ({dt_step:.2f}s/paso)",
                **_gpu_stats(),
            }
            step_trace.append({
                "stage": "dit",
                "step": cur_step,
                "total_steps": tot_steps,
                "step_s": round(dt_step, 3),
                "elapsed_s": round(now - t_run_start, 2),
                "preview_url": preview_url,
            })
            send(step_info)

        # Intercept H3 video VAE decode cleanly
        orig_decode_u8 = self.model.vae.decode_to_cpu_uint8

        def intercepted_h3_decode(video_latents):
            # video_latents: [1, 24, T_lat, H_lat, W_lat]
            t_lat = int(video_latents.shape[2])
            h_lat = int(video_latents.shape[3])
            w_lat = int(video_latents.shape[4])
            t_tok, h_tok, w_tok = t_lat, h_lat // 2, w_lat // 2
            tracker["grid"] = (t_tok, h_tok, w_tok)

            if "dit_total_s" not in stage_times and tracker["dit_start"] is not None:
                stage_times["dit_total_s"] = round(time.perf_counter() - tracker["dit_start"], 3)

            cap = getattr(self.model.transformer, "_h3_dwd_capture", {})
            h_pre = cap.get("h_pre_norm")
            curve_row = cap.get("curve_row")
            if h_pre is not None:
                hf = h_pre.float()
                _append_run_log(
                    f"[{run_id}] Captured h_pre_norm: shape={tuple(h_pre.shape)} dtype={h_pre.dtype} "
                    f"finite={bool(torch.isfinite(hf).all().item())} min={hf.min().item():.2f} "
                    f"max={hf.max().item():.2f} std={hf.std().item():.2f} curve={curve_row.tolist() if curve_row is not None else None}"
                )
                try:
                    torch.save(
                        {"h_pre_norm": h_pre, "curve_row": curve_row, "grid": (t_tok, h_tok, w_tok), "adapter_mode": adapter_mode},
                        str(OUTPUTS_DIR.parent / "checkpoints" / "last_h_tokens.pt"),
                    )
                except Exception:
                    pass

            send({
                "stage": "capture_tokens",
                "progress_pct": 80,
                "stage_times": dict(stage_times),
                "message": (
                    f"Tokens h 50ª capa capturados: {tuple(h_pre.shape) if h_pre is not None else None} "
                    f"(grid {t_tok}×{h_tok}×{w_tok}, {cap.get('call_count', 0)} llamadas DiT)."
                ),
                **_gpu_stats(),
            })

            # Unload MMGP transformer blocks so decoder gets full 12 GB VRAM
            if self.offload_obj is not None:
                try:
                    self.offload_obj.unload_all()
                except Exception:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # ---- PATH A: DWD ONLY (100% WITHOUT VIDEO VAE DECODER!) ----
            if decode_mode == "dwd_only":
                if h_pre is None or curve_row is None:
                    raise RuntimeError("No se capturaron tokens h de MiniMaxH3Transformer.")
                send({
                    "stage": "decode_dwd",
                    "progress_pct": 84,
                    "message": f"Decodificando SIN VAE Decoder con SolH3DWDHead oficial ({adapter_mode})...",
                    **_gpu_stats(),
                })
                t_dwd = time.perf_counter()
                self.sol_head.to(device="cuda", dtype=torch.bfloat16).eval()

                def _cb(ci, cn):
                    send({
                        "stage": "decode_dwd",
                        "progress_pct": 84 + int(10 * ci / max(cn, 1)),
                        "message": f"SolH3DWDHead (0% VAE) bloque temporal {ci}/{cn}...",
                        **_gpu_stats(),
                    })

                rgb_fhwc = self.sol_head.decode_tokens(
                    h_pre, curve_row, (t_tok, h_tok, w_tok),
                    max_blocks_per_chunk=2,
                    rgb_mode="calibrated_fused_turbo" if adapter_mode == "head_only" else "native_imagenet",
                    progress_cb=_cb,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dwd_s = time.perf_counter() - t_dwd
                self.sol_head.to(device="cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                tracker["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["vae_decode_s"] = 0.0
                tracker["dwd_video_fhwc"] = rgb_fhwc.numpy()
                _append_run_log(f"[{run_id}] SolH3DWDHead (0% VAE) finished in {dwd_s:.2f}s")
                # Return [1, 3, F, H, W] CPU uint8 matching native decode_to_cpu_uint8 contract
                return rgb_fhwc.permute(3, 0, 1, 2).unsqueeze(0).contiguous()

            # ---- PATH B: NATIVE H3 VIDEO VAE (vae_native / ab_compare) ----
            send({
                "stage": "decode_vae",
                "progress_pct": 83,
                "message": "Decodificando con H3 Native Video VAE (3.0 GB INT8 ConvRot)...",
                **_gpu_stats(),
            })
            t_vae = time.perf_counter()
            vae_out = orig_decode_u8(video_latents)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            vae_s = time.perf_counter() - t_vae
            tracker["vae_decode_s"] = round(vae_s, 3)
            stage_times["vae_decode_s"] = round(vae_s, 3)
            tracker["vae_video_fhwc"] = _cthw_u8_to_fhwc_u8(vae_out)
            _append_run_log(f"[{run_id}] H3 Native VAE decode finished in {vae_s:.2f}s")

            # In ab_compare mode, ALSO decode the exact same tokens with SolH3DWDHead (0% VAE)!
            if decode_mode == "ab_compare" and h_pre is not None and curve_row is not None:
                if self.offload_obj is not None:
                    try:
                        self.offload_obj.unload_all()
                    except Exception:
                        pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                send({
                    "stage": "decode_dwd",
                    "progress_pct": 90,
                    "stage_times": dict(stage_times),
                    "message": f"H3 VAE terminó en {vae_s:.2f}s. Ejecutando SolH3DWDHead (0% VAE) sobre los mismos tokens h...",
                    **_gpu_stats(),
                })
                t_dwd = time.perf_counter()
                self.sol_head.to(device="cuda", dtype=torch.bfloat16).eval()
                rgb_fhwc = self.sol_head.decode_tokens(
                    h_pre, curve_row, (t_tok, h_tok, w_tok),
                    max_blocks_per_chunk=2,
                    rgb_mode="calibrated_fused_turbo" if adapter_mode == "head_only" else "native_imagenet",
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dwd_s = time.perf_counter() - t_dwd
                self.sol_head.to(device="cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                tracker["dwd_decode_s"] = round(dwd_s, 3)
                stage_times["dwd_decode_s"] = round(dwd_s, 3)
                tracker["dwd_video_fhwc"] = rgb_fhwc.numpy()
                _append_run_log(f"[{run_id}] SolH3DWDHead (0% VAE) finished in {dwd_s:.2f}s")

            return vae_out

        self.model.vae.decode_to_cpu_uint8 = intercepted_h3_decode
        try:
            with torch.no_grad():
                gen_result = self.model.generate(
                    input_prompt=prompt,
                    frame_num=num_frames,
                    height=height,
                    width=width,
                    fps=fps,
                    sampling_steps=int(sampling_steps),
                    seed=int(seed),
                    callback=step_callback,
                )
        finally:
            self.model.vae.decode_to_cpu_uint8 = orig_decode_u8
            reset_h3_dwd_capture(self.model.transformer, enabled=False)

        audio_np = None
        audio_sr = 24000
        if isinstance(gen_result, dict):
            a_raw = gen_result.get("audio")
            if torch.is_tensor(a_raw):
                audio_np = a_raw.detach().float().cpu().numpy()
            elif a_raw is not None:
                audio_np = np.asarray(a_raw, dtype=np.float32)
            audio_sr = int(gen_result.get("audio_sampling_rate", 24000) or 24000)

        total_gen_s = time.perf_counter() - t_run_start
        stage_times["total_s"] = round(total_gen_s, 3)

        send({
            "stage": "encoding",
            "progress_pct": 96,
            "stage_times": dict(stage_times),
            "message": "Codificando MP4 + audio sincronizado H3 y calculando métricas...",
            **_gpu_stats(),
        })

        outputs_meta: Dict[str, Any] = {}
        metrics: Dict[str, Any] = {}

        if tracker["vae_video_fhwc"] is not None:
            vae_arr = tracker["vae_video_fhwc"][:num_frames]
            vae_mp4 = OUTPUTS_DIR / f"{run_id}_h3_vae.mp4"
            _save_mp4(vae_arr, vae_mp4, fps=fps, audio_np=audio_np, audio_sr=audio_sr)
            outputs_meta["vae_video_url"] = f"/outputs/{vae_mp4.name}"
            outputs_meta["vae_video_path"] = str(vae_mp4)
            kf = OUTPUTS_DIR / f"{run_id}_vae_mid.png"
            Image.fromarray(vae_arr[vae_arr.shape[0] // 2]).save(str(kf))
            outputs_meta["vae_mid_png"] = f"/outputs/{kf.name}"

        if tracker["dwd_video_fhwc"] is not None:
            dwd_arr = tracker["dwd_video_fhwc"][:num_frames]
            dwd_mp4 = OUTPUTS_DIR / f"{run_id}_h3_dwd_novae.mp4"
            _save_mp4(dwd_arr, dwd_mp4, fps=fps, audio_np=audio_np, audio_sr=audio_sr)
            outputs_meta["dwd_video_url"] = f"/outputs/{dwd_mp4.name}"
            outputs_meta["dwd_video_path"] = str(dwd_mp4)
            kf = OUTPUTS_DIR / f"{run_id}_dwd_mid.png"
            Image.fromarray(dwd_arr[dwd_arr.shape[0] // 2]).save(str(kf))
            outputs_meta["dwd_mid_png"] = f"/outputs/{kf.name}"

            # Optional NVIDIA RTX VSR post-upscale
            if rtx_vsr_scale and float(rtx_vsr_scale) >= 1.1 and RTX_VSR_PYTHON.is_file() and RTX_VSR_WORKER.is_file():
                send({
                    "stage": "encoding",
                    "progress_pct": 98,
                    "stage_times": dict(stage_times),
                    "message": f"Aplicando RTX VSR {rtx_vsr_scale}x ({rtx_vsr_quality}) sobre salida H3-DWD...",
                    **_gpu_stats(),
                })
                vsr_mp4 = OUTPUTS_DIR / f"{run_id}_h3_dwd_rtxvsr_{rtx_vsr_scale}x.mp4"
                env = os.environ.copy()
                if FFMPEG_WRAPPER.is_file():
                    env["FFMPEG_BINARY"] = str(FFMPEG_WRAPPER)
                if FFPROBE_WRAPPER.is_file():
                    env["FFPROBE_BINARY"] = str(FFPROBE_WRAPPER)
                t_vsr = time.perf_counter()
                proc = subprocess.run(
                    [
                        str(RTX_VSR_PYTHON), str(RTX_VSR_WORKER),
                        "--input", str(dwd_mp4),
                        "--output", str(vsr_mp4),
                        "--scale", str(float(rtx_vsr_scale)),
                        "--quality", str(rtx_vsr_quality),
                    ],
                    env=env, capture_output=True, text=True,
                )
                vsr_s = time.perf_counter() - t_vsr
                if proc.returncode == 0 and vsr_mp4.is_file():
                    stage_times["rtx_vsr_s"] = round(vsr_s, 3)
                    stage_times["total_with_vsr_s"] = round(time.perf_counter() - t_run_start, 3)
                    outputs_meta["vsr_video_url"] = f"/outputs/{vsr_mp4.name}"
                    outputs_meta["vsr_video_path"] = str(vsr_mp4)
                    _append_run_log(f"[{run_id}] RTX VSR {rtx_vsr_scale}x finished in {vsr_s:.2f}s")

        if tracker["vae_video_fhwc"] is not None and tracker["dwd_video_fhwc"] is not None:
            vae_arr = tracker["vae_video_fhwc"][:num_frames]
            dwd_arr = tracker["dwd_video_fhwc"][:num_frames]
            metrics = compute_video_metrics(dwd_arr, vae_arr)
            if tracker["dwd_decode_s"] > 0:
                metrics["decode_speedup_x"] = round(tracker["vae_decode_s"] / tracker["dwd_decode_s"], 2)
            cmp_mp4 = OUTPUTS_DIR / f"{run_id}_compare_vae_vs_dwd.mp4"
            _make_side_by_side_mp4(
                vae_arr, dwd_arr, cmp_mp4,
                left_label=f"H3 Native VAE ({tracker['vae_decode_s']:.2f}s)",
                right_label=f"H3-DWD 0% VAE ({tracker['dwd_decode_s']:.2f}s)",
                fps=fps, audio_np=audio_np, audio_sr=audio_sr,
            )
            outputs_meta["compare_video_url"] = f"/outputs/{cmp_mp4.name}"
            outputs_meta["compare_video_path"] = str(cmp_mp4)

        record = {
            "run_id": run_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": "MiniMax-H3 Pruned 20B INT8 ConvRot",
            "decode_mode": decode_mode,
            "adapter_mode": adapter_mode,
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "duration_s": duration_s,
            "sampling_steps": int(sampling_steps),
            "fps": fps,
            "seed": int(seed),
            "grid": tracker["grid"],
            "stage_times": stage_times,
            "metrics": metrics,
            "gpu": _gpu_stats(),
            "outputs": outputs_meta,
            "step_trace": step_trace,
        }
        _append_benchmark(record)
        _append_run_log(
            f"[{run_id}] DONE mode={decode_mode} adapter={adapter_mode} total={stage_times['total_s']:.2f}s "
            f"dit={stage_times.get('dit_total_s', 0):.2f}s vae={stage_times.get('vae_decode_s', 0):.2f}s "
            f"dwd={stage_times.get('dwd_decode_s', 0):.2f}s metrics={metrics}"
        )
        send({
            "stage": "done",
            "progress_pct": 100,
            "elapsed_s": round(stage_times["total_s"], 2),
            "stage_times": stage_times,
            "metrics": metrics,
            "record": record,
            "message": f"Completado en {stage_times['total_s']:.2f}s.",
            **_gpu_stats(),
        })
        return record
