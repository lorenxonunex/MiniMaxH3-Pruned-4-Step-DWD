"""Portable runtime paths for the MiniMax H3 DWD lab. Model weights are external."""
from pathlib import Path
import os

LAB_ROOT = Path(os.getenv("H3_DWD_HOME", Path(__file__).resolve().parent)).expanduser().resolve()
STATIC_DIR = LAB_ROOT / "static"
CHECKPOINTS_DIR = LAB_ROOT / "checkpoints"
OUTPUTS_DIR = LAB_ROOT / "outputs"
PREVIEWS_DIR = LAB_ROOT / "previews"
LOGS_DIR = LAB_ROOT / "logs"
for _d in (STATIC_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, PREVIEWS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

FEYMAN_ENGINE_APP = Path(os.getenv("FEYMAN_ENGINE_APP", "/path/to/FeymanField/vendor/feyman-engine/app")).expanduser()
FEYMAN_PYTHON = Path(os.getenv("FEYMAN_PYTHON", str(FEYMAN_ENGINE_APP / "env/bin/python"))).expanduser()
SHARED_CKPTS_DIR = Path(os.getenv("H3_DWD_CKPTS_DIR", "/path/to/shared/checkpoints")).expanduser()

def _model_path(env_name: str, relative: str) -> Path:
    return Path(os.getenv(env_name, str(SHARED_CKPTS_DIR / relative))).expanduser()

H3_PRUNED_CKPT = _model_path("H3_PRUNED_CKPT", "minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors")
H3_DEFAULTS_JSON = Path(os.getenv("H3_DEFAULTS_JSON", str(FEYMAN_ENGINE_APP / "defaults/minimax_h3_fused_turbo.json"))).expanduser()
H3_TEXT_ENCODER_AWQ = _model_path("H3_TEXT_ENCODER_AWQ", "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
H3_TEXT_ENCODER_GGUF = _model_path("H3_TEXT_ENCODER_GGUF", "minimax_h3/qwen3vl-32B-MiniMax-H3-Q2_K.gguf")
H3_VIDEO_VAE = _model_path("H3_VIDEO_VAE", "minimax_h3/vae/minimax_h3_video_vae_int8_convrot.safetensors")
H3_AUDIO_VAE = _model_path("H3_AUDIO_VAE", "minimax_h3/vae/minimax_h3_audio_vae_fp32.safetensors")
H3_TAE_CKPT = _model_path("H3_TAE_CKPT", "preview_decoders/taeh3.safetensors")
PI_H3_4STEP_ADAPTER = _model_path("PI_H3_4STEP_ADAPTER", "pi-H3/pi_h3_4step_dwd_adapter/diffusion_pytorch_model.safetensors")
PI_H3_2STEP_ADAPTER = _model_path("PI_H3_2STEP_ADAPTER", "pi-H3/pi_h3_2step_dwd_adapter/diffusion_pytorch_model.safetensors")

RTX_VSR_PYTHON = Path(os.getenv("RTX_VSR_PYTHON", "/path/to/rtx-vsr/.venv/bin/python")).expanduser()
RTX_VSR_WORKER = Path(os.getenv("RTX_VSR_WORKER", str(FEYMAN_ENGINE_APP / "app/rtx_vsr_worker.py"))).expanduser()
FFMPEG_WRAPPER = Path(os.getenv("FFMPEG_WRAPPER", str(FEYMAN_ENGINE_APP / "ffmpeg_wrappers/ffmpeg"))).expanduser()
FFPROBE_WRAPPER = Path(os.getenv("FFPROBE_WRAPPER", str(FEYMAN_ENGINE_APP / "ffmpeg_wrappers/ffprobe"))).expanduser()
BENCHMARKS_JSONL = LAB_ROOT / "results/benchmarks.jsonl"
RUNS_LOG = LOGS_DIR / "runs.log"
SERVER_HOST = os.getenv("H3_DWD_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("H3_DWD_PORT", "8088"))
