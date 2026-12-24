# MiniMax H3 Pruned 4-Step DWD

**Decoding Without a Decoder for MiniMax H3 Pruned Fused Turbo 4-step.** This repository documents a measured local experiment that replaces the native H3 video VAE decode with a direct pixel head operating on the final DiT video tokens.

> **What the result does and does not establish:** the successful `head_only` path leaves the MiniMax H3 Pruned Fused Turbo 4-step transformer unmodified and does not apply the full pi-H3 transformer adapter. It **does reuse the official pi-H3 `SolH3DWDHead` weights** (107 decoder tensors) and adds a calibrated RGB affine mapping for H3 Fused Turbo. This is a cross-model transfer result, not a newly trained H3 decoder from scratch and not a claim of independence from pi-H3.

## Measured result

The final same-run A/B benchmark used the same H3 generation and compared native Video VAE decoding against direct DWD decoding:

| Resolution | Native H3 VAE decode | DWD decode | Decode-only speedup | PSNR | SSIM | LPIPS | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 864×480 | 54.820 s | 4.215 s | **13.01×** | 26.628 dB | 0.8915 | 0.0802 | 7.79 GB |
| 1280×704 | 85.206 s | 8.819 s | **9.66×** | 27.204 dB | 0.8741 | 0.1096 | 8.21 GB |

These are **decoder-only** timing ratios, not end-to-end generation speedups. The final 480p DWD-only run also decoded in 4.226 s; the 720p DWD-only run decoded in 8.996 s. Measurements came from a single RTX 3060 12 GB, 4 sampling steps, 24 fps, and a 5.17 s H3 clip. The MP4 muxer reports 123 encoded frames for the 124-frame request; see the report for this and other measurement details.

### Included evidence

- [`artifacts/ab-compare-480p.mp4`](artifacts/ab-compare-480p.mp4) — final 480p native-VAE vs DWD side-by-side output.
- [`artifacts/dwd-only-720p.mp4`](artifacts/dwd-only-720p.mp4) — 720p DWD-only output, with no native video VAE decode.
- [`results/benchmarks.jsonl`](results/benchmarks.jsonl) — nine recorded runs, including failed iterations and the successful comparisons. Local absolute paths and per-step logs were removed.
- [`docs/technical_report.pdf`](docs/technical_report.pdf) — architecture, token capture, calibration, experiment chronology, results, limitations, and reproducibility details.
- [`docs/technical_report.html`](docs/technical_report.html) — source for the PDF report.

## What changed during the experiment

The initial head-only run produced poor color agreement (6.710 dB PSNR). A later run exposed an autocast dtype conflict between BF16 DWD tensors and FlashAttention. After making the DWD decode path disable the outer FP16 autocast, the head ran reliably. Calibrating the H3 Fused Turbo output with the affine RGB mapping in `h3_sol_dwd.py` raised the 480p comparison to 26.673 dB PSNR; the final recorded run measured 26.628 dB. At 720p the comparison measured 27.204 dB PSNR.

The full `pi_h3_4step` adapter was also tested as a control. That path applies 138 LoRA hooks and swaps 50 AdaLN modules, while `head_only` applies none of those transformer changes. The full-adapter row is retained in the benchmark file for transparency. Its color mapping differs from the calibrated `head_only` path, so it is not a controlled quality comparison between adapter modes.

## Architecture

1. Run the MiniMax H3 Pruned Fused Turbo DiT in its native 4-step schedule.
2. A forward hook captures the generated video-token subset immediately before H3's final layer normalization/modulation: `h_pre_norm ∈ BF16[B,N,5376]`. The same hook captures the 8-dimensional final timestep curve row and preserves H3's target-token inverse order.
3. Apply the DWD head's timestep-conditioned normalization: SiLU + linear projection of the curve to `(scale, shift)`, followed by LayerNorm and affine modulation of `h_pre_norm`.
4. Expand each 5376-dimensional token into four 2048-dimensional spatial sub-tokens; refine them with eight Sol blocks (32 attention heads × 64 dimensions, SwiGLU width 8192, shifted 5×16×16 token windows, four learned register tokens plus one zero token).
5. Project the refined patches directly to RGB. Temporal groups project to 17 output frames (one first-frame path plus four 4-frame patches). Decode in bounded temporal chunks and apply the empirically calibrated RGB gain/bias for H3 Fused Turbo.

The native Video VAE is called only by `ab_compare` and `vae_native` modes. `dwd_only` replaces that decode call and records `vae_decode_s=0`. The audio path remains in the H3 pipeline; this experiment concerns the **video** decoder. Both selected MP4 files retain mono 32 kHz AAC audio from the H3 generation.

## Exact model files used (not included)

Set these paths through `config.py` environment variables or use the shared checkpoint directory layout:

| Component | Exact filename / relative path |
|---|---|
| H3 Pruned Fused Turbo 4-step DiT | `minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors` |
| H3 Qwen3-VL 32B NVFP4/AWQ text encoder | `minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| Native H3 video VAE (A/B baseline only) | `minimax_h3/vae/minimax_h3_video_vae_int8_convrot.safetensors` |
| Native H3 audio VAE | `minimax_h3/vae/minimax_h3_audio_vae_fp32.safetensors` |
| pi-H3 4-step DWD adapter containing `SolH3DWDHead` | `pi-H3/pi_h3_4step_dwd_adapter/diffusion_pytorch_model.safetensors` |

`head_only` loads the last adapter's DWD normalization and pixel-refiner tensors. It does **not** apply the adapter's 50-block LoRA/AdaLN transformer overlay. `pi_h3_4step` applies that overlay as well. No model or adapter checkpoint is committed; `.gitignore` excludes model weights, latent token caches, and runtime outputs.

## Setup and reproduction

The full runner is an integration with Feyman Engine's MiniMax H3 implementation and MMGP. It is not a standalone pip-only model loader. Use a licensed local H3 installation with compatible CUDA/PyTorch, MMGP, the official adapter, FFmpeg, and RTX VSR only if you request the optional upscale.

```bash
export FEYMAN_ENGINE_APP=/path/to/FeymanField/vendor/feyman-engine/app
export FEYMAN_PYTHON="$FEYMAN_ENGINE_APP/env/bin/python"
export H3_DWD_CKPTS_DIR=/path/to/shared/checkpoints
export H3_PRUNED_CKPT="$H3_DWD_CKPTS_DIR/minimax_h3_fused_refdelta_r1024_turbo8_mystic07_int8_convrot.safetensors"
export H3_DWD_HOST=127.0.0.1
export H3_DWD_PORT=8088
./start.sh
```

`config.py` supports explicit overrides for every model and adapter file (`H3_TEXT_ENCODER_AWQ`, `H3_VIDEO_VAE`, `H3_AUDIO_VAE`, `PI_H3_4STEP_ADAPTER`, and others). The runner uses MMGP profile 4 with `pinnedMemory=False` and a 7 GB transformer budget in the recorded RTX 3060 setup.

Run CPU-safe software and evidence checks without loading a model or starting a render:

```bash
"$FEYMAN_PYTHON" -m unittest discover -s tests -v
```

The included tests verify H3 token-hook selection/order, Sol window partition and RoPE geometry, and recorded benchmark integrity. They do not claim to reproduce the GPU A/B generation; the GPU results are the archived benchmark records above.

## License and attribution

Original lab code is MIT licensed. The `SolH3DWDHead` and hook implementation is based on [Lakonik/LakonLab](https://github.com/Lakonik/LakonLab), whose code is Apache-2.0; both licenses are retained in [`licenses/`](licenses/). MiniMax H3 and pi-H3 adapter weights are not included and remain governed by the [MiniMax H3 Community License](licenses/MINIMAX_H3_COMMUNITY_LICENSE.md). See [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) before use or distribution.

## References

- Chen et al., [Decoding Without a Decoder: Direct Pixel Prediction from Diffusion Transformers](https://arxiv.org/abs/2611.22287), 2026.
- Chen et al., [pi-H3: Video Generation in 2–4 Steps Without a VAE Decoder](https://github.com/Lakonik/LakonLab), 2026.
- [MiniMax H3 Community License and pi-H3 adapter card](https://huggingface.co/Lakonik/pi-H3).
