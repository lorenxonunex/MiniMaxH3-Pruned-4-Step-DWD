"""
MiniMax H3 DWD Lab Web Server (FastAPI, port 8088).

Endpoints:
  GET  /               -> Interactive Step-by-Step MiniMax H3 DWD Lab Web UI
  GET  /api/status     -> GPU status, H3 model state, pi-H3 adapter status, active job
  GET  /api/stream     -> SSE real-time stream of step-by-step generation events
  POST /api/generate   -> Run MiniMax-H3 Pruned (ab_compare | dwd_only | vae_native)
  GET  /api/benchmarks -> All timed benchmark records (logs/benchmarks.jsonl)
  GET  /api/logs       -> Tail of logs/runs.log
  POST /api/unload     -> Unload H3 model from VRAM/RAM
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    BENCHMARKS_JSONL,
    H3_PRUNED_CKPT,
    OUTPUTS_DIR,
    PI_H3_2STEP_ADAPTER,
    PI_H3_4STEP_ADAPTER,
    PREVIEWS_DIR,
    RUNS_LOG,
    SERVER_HOST,
    SERVER_PORT,
    STATIC_DIR,
)
from h3_runner import MiniMaxH3DWDRunner, _append_run_log, _gpu_stats

app = FastAPI(title="MiniMax H3 DWD Lab (Decoding Without a Decoder)", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/previews", StaticFiles(directory=str(PREVIEWS_DIR)), name="previews")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

runner = MiniMaxH3DWDRunner()
job_lock = threading.Lock()
state_lock = threading.Lock()

active_job: Dict[str, Any] = {
    "running": False,
    "stage": "idle",
    "progress_pct": 0,
    "message": "Listo para probar MiniMax-H3 Pruned + pi-H3 DWD (0% VAE Decoder).",
    "started_at": None,
    "last_event": None,
    "events": [],
    "error": None,
}
sse_subscribers: List[queue.Queue] = []


def _broadcast(event: Dict[str, Any]) -> None:
    with state_lock:
        active_job["stage"] = event.get("stage", active_job["stage"])
        if "progress_pct" in event:
            active_job["progress_pct"] = event["progress_pct"]
        if "message" in event:
            active_job["message"] = event["message"]
        active_job["last_event"] = event
        active_job["events"].append(event)
        if len(active_job["events"]) > 120:
            active_job["events"] = active_job["events"][-120:]
        dead = []
        for q in sse_subscribers:
            try:
                q.put_nowait(event)
            except Exception:
                dead.append(q)
        for q in dead:
            if q in sse_subscribers:
                sse_subscribers.remove(q)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        default=(
            "A cinematic medium shot of a sleek red vintage sports car driving along a sunlit coastal highway at golden hour, "
            "ocean waves crashing below the cliffs, warm light glinting off the hood, crisp natural detail and engine hum."
        )
    )
    decode_mode: str = Field(default="ab_compare", description="ab_compare | dwd_only | vae_native")
    adapter_mode: str = Field(default="head_only", description="head_only | pi_h3_4step | pi_h3_2step")
    width: int = Field(default=864, ge=256, le=1344)
    height: int = Field(default=480, ge=256, le=768)
    num_frames: int = Field(default=124, ge=124, le=243)
    sampling_steps: int = Field(default=4, ge=2, le=12)
    fps: float = Field(default=24.0, ge=8.0, le=30.0)
    seed: int = Field(default=42)
    rtx_vsr_scale: float = Field(default=0.0, ge=0.0, le=3.0)
    rtx_vsr_quality: str = Field(default="ULTRA")
    tag: str = Field(default="")


def _read_benchmarks() -> List[Dict[str, Any]]:
    if not BENCHMARKS_JSONL.is_file():
        return []
    out = []
    with open(BENCHMARKS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return list(reversed(out))


@app.get("/", response_class=HTMLResponse)
def index():
    html_file = STATIC_DIR / "index.html"
    if not html_file.is_file():
        return HTMLResponse("<h1>MiniMax H3 DWD Lab</h1><p>UI not found.</p>", status_code=500)
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/status")
def get_status():
    with state_lock:
        job_copy = {
            "running": active_job["running"],
            "stage": active_job["stage"],
            "progress_pct": active_job["progress_pct"],
            "message": active_job["message"],
            "started_at": active_job["started_at"],
            "error": active_job["error"],
            "last_event": active_job["last_event"],
            "recent_events": active_job["events"][-30:],
        }
    return {
        "gpu": _gpu_stats(),
        "h3_loaded": runner.model is not None,
        "h3_ckpt_ready": H3_PRUNED_CKPT.is_file(),
        "pi_h3_4step_ready": PI_H3_4STEP_ADAPTER.is_file(),
        "pi_h3_2step_ready": PI_H3_2STEP_ADAPTER.is_file(),
        "active_adapter": str(runner.adapter_ctrl.active_adapter_path.parent.name)
        if (runner.adapter_ctrl and runner.adapter_ctrl.active_adapter_path)
        else "head_only",
        "job": job_copy,
        "port": SERVER_PORT,
    }


@app.get("/api/stream")
async def stream_events():
    q: queue.Queue = queue.Queue(maxsize=200)
    with state_lock:
        sse_subscribers.append(q)
        snapshot = active_job["last_event"]

    async def gen():
        try:
            if snapshot is not None:
                yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            while True:
                try:
                    ev = await asyncio.get_event_loop().run_in_executor(None, q.get, True, 15.0)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    yield f"data: {json.dumps({'stage': 'heartbeat', 'gpu': _gpu_stats(), 'ts': time.time()})}\n\n"
        finally:
            with state_lock:
                if q in sse_subscribers:
                    sse_subscribers.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/generate")
def start_generate(req: GenerateRequest):
    if not job_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Ya hay una tarea corriendo en GPU.")

    with state_lock:
        active_job.update({
            "running": True,
            "stage": "starting",
            "progress_pct": 1,
            "message": f"Iniciando MiniMax-H3 Pruned ({req.decode_mode}, {req.adapter_mode}, {req.width}×{req.height}, {req.num_frames}f)...",
            "started_at": time.time(),
            "error": None,
            "events": [],
        })

    def _worker():
        try:
            runner.generate(
                prompt=req.prompt,
                decode_mode=req.decode_mode,
                adapter_mode=req.adapter_mode,
                width=req.width,
                height=req.height,
                num_frames=req.num_frames,
                sampling_steps=req.sampling_steps,
                fps=req.fps,
                seed=req.seed,
                rtx_vsr_scale=req.rtx_vsr_scale,
                rtx_vsr_quality=req.rtx_vsr_quality,
                tag=req.tag,
                emit=_broadcast,
            )
        except Exception as e:
            import traceback
            err_msg = f"Error en generación H3: {e}"
            _append_run_log(err_msg + "\n" + traceback.format_exc())
            with state_lock:
                active_job["error"] = str(e)
            _broadcast({"stage": "error", "progress_pct": 0, "message": err_msg, "error": str(e)})
        finally:
            with state_lock:
                active_job["running"] = False
            job_lock.release()

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "decode_mode": req.decode_mode, "adapter_mode": req.adapter_mode}


@app.get("/api/benchmarks")
def list_benchmarks():
    return {"benchmarks": _read_benchmarks()}


@app.get("/api/logs")
def get_logs(lines: int = 120):
    if not RUNS_LOG.is_file():
        return {"text": ""}
    all_lines = RUNS_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()
    return {"text": "\n".join(all_lines[-lines:])}


@app.post("/api/unload")
def unload():
    if not job_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Hay una generación en curso.")
    try:
        runner.unload()
        return {"ok": True, "gpu": _gpu_stats()}
    finally:
        job_lock.release()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")
