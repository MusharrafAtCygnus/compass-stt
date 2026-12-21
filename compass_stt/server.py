"""Production HTTP server for Compass STT.

OpenAI-compatible transcription endpoint plus health, readiness and Prometheus metrics::

    pip install -e ".[server]"
    COMPASS_MODEL=best.pt compass-stt-serve --host 0.0.0.0 --port 8000

    curl -F file=@clip.wav http://localhost:8000/v1/audio/transcriptions
    curl -F file=@clip.mp3 -F response_format=srt http://localhost:8000/v1/audio/transcriptions

Configuration (environment variables; CLI flags of ``compass-stt-serve`` override them):

=============================  ==========  ===================================================
``COMPASS_MODEL``              (required)  checkpoint path (``best.pt``)
``COMPASS_DEVICE``             auto        ``cuda``, ``cpu`` or ``cuda:N``
``COMPASS_QUANTIZE``           (unset)     ``int8``: dynamic int8 linear layers (CPU only)
``COMPASS_API_KEYS``           (unset)     comma-separated bearer tokens; unset = no auth
``COMPASS_MAX_UPLOAD_MB``      100         reject larger uploads (413)
``COMPASS_MAX_AUDIO_SECONDS``  7200        reject longer audio (413)
``COMPASS_MAX_CONCURRENCY``    1           transcriptions running at once (per process)
``COMPASS_MAX_QUEUE``          16          waiting requests beyond that are rejected (503)
``COMPASS_REQUEST_TIMEOUT``    900         seconds before a request returns 504
``COMPASS_BEAM_SIZE``          5           default beam size
``COMPASS_LOG_LEVEL``          INFO
=============================  ==========  ===================================================

Inference runs in a worker thread, so the event loop keeps serving health checks and
metrics while a long file is being transcribed. Scale out with more processes/replicas
(one model copy each), not with ``COMPASS_MAX_CONCURRENCY`` on a single GPU.
"""
import argparse
import asyncio
import contextlib
import io
import json
import logging
import os
import secrets
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("compass_stt.server")

RESPONSE_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")


# --------------------------------------------------------------------------- config
def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else default


@dataclass
class ServerConfig:
    model_path: str = ""
    device: Optional[str] = None
    quantize: Optional[str] = None
    api_keys: List[str] = field(default_factory=list)
    max_upload_mb: float = 100.0
    max_audio_seconds: float = 7200.0
    max_concurrency: int = 1
    max_queue: int = 16
    request_timeout: float = 900.0
    beam_size: int = 5

    @classmethod
    def from_env(cls) -> "ServerConfig":
        keys = [k.strip() for k in os.environ.get("COMPASS_API_KEYS", "").split(",") if k.strip()]
        return cls(
            model_path=os.environ.get("COMPASS_MODEL", ""),
            device=os.environ.get("COMPASS_DEVICE") or None,
            quantize=os.environ.get("COMPASS_QUANTIZE") or None,
            api_keys=keys,
            max_upload_mb=_env_float("COMPASS_MAX_UPLOAD_MB", 100.0),
            max_audio_seconds=_env_float("COMPASS_MAX_AUDIO_SECONDS", 7200.0),
            max_concurrency=max(1, _env_int("COMPASS_MAX_CONCURRENCY", 1)),
            max_queue=max(0, _env_int("COMPASS_MAX_QUEUE", 16)),
            request_timeout=_env_float("COMPASS_REQUEST_TIMEOUT", 900.0),
            beam_size=max(1, _env_int("COMPASS_BEAM_SIZE", 5)),
        )


# --------------------------------------------------------------------------- metrics
class Metrics:
    """Minimal thread-safe Prometheus text exposition (no client library needed)."""

    BUCKETS = (0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 900)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: Dict[str, int] = {}
        self.audio_seconds = 0.0
        self.inference_seconds = 0.0
        self.latency_buckets = [0] * len(self.BUCKETS)
        self.latency_count = 0
        self.latency_sum = 0.0
        self.in_flight = 0
        self.queued = 0

    def observe(self, status: int, latency: float, audio_s: float = 0.0, infer_s: float = 0.0) -> None:
        with self._lock:
            key = str(status)
            self.requests[key] = self.requests.get(key, 0) + 1
            self.audio_seconds += audio_s
            self.inference_seconds += infer_s
            self.latency_count += 1
            self.latency_sum += latency
            for i, b in enumerate(self.BUCKETS):
                if latency <= b:
                    self.latency_buckets[i] += 1

    def render(self, model_loaded: bool) -> str:
        with self._lock:
            out = [
                "# HELP compass_stt_requests_total Transcription requests by HTTP status.",
                "# TYPE compass_stt_requests_total counter",
            ]
            out += [f'compass_stt_requests_total{{status="{k}"}} {v}' for k, v in sorted(self.requests.items())]
            out += [
                "# HELP compass_stt_audio_seconds_total Seconds of audio transcribed.",
                "# TYPE compass_stt_audio_seconds_total counter",
                f"compass_stt_audio_seconds_total {self.audio_seconds:.3f}",
                "# HELP compass_stt_inference_seconds_total Seconds spent in model inference.",
                "# TYPE compass_stt_inference_seconds_total counter",
                f"compass_stt_inference_seconds_total {self.inference_seconds:.3f}",
                "# HELP compass_stt_request_latency_seconds End-to-end request latency.",
                "# TYPE compass_stt_request_latency_seconds histogram",
            ]
            for b, c in zip(self.BUCKETS, self.latency_buckets):
                out.append(f'compass_stt_request_latency_seconds_bucket{{le="{b}"}} {c}')
            out += [
                f'compass_stt_request_latency_seconds_bucket{{le="+Inf"}} {self.latency_count}',
                f"compass_stt_request_latency_seconds_sum {self.latency_sum:.3f}",
                f"compass_stt_request_latency_seconds_count {self.latency_count}",
                "# HELP compass_stt_in_flight Transcriptions running now.",
                "# TYPE compass_stt_in_flight gauge",
                f"compass_stt_in_flight {self.in_flight}",
                "# HELP compass_stt_queued Requests waiting for a worker.",
                "# TYPE compass_stt_queued gauge",
                f"compass_stt_queued {self.queued}",
                "# HELP compass_stt_model_loaded 1 when the model is ready.",
                "# TYPE compass_stt_model_loaded gauge",
                f"compass_stt_model_loaded {int(model_loaded)}",
            ]
        return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- formatting
def format_result(result: dict, response_format: str, duration: float) -> tuple:
    """Returns ``(body, media_type)`` for an OpenAI-style ``response_format``."""
    from .transcribe import write_srt, write_vtt

    if response_format == "text":
        return result["text"].strip() + "\n", "text/plain; charset=utf-8"
    if response_format in ("srt", "vtt"):
        buf = io.StringIO()
        (write_srt if response_format == "srt" else write_vtt)(result, buf)
        return buf.getvalue(), ("application/x-subrip" if response_format == "srt" else "text/vtt") + "; charset=utf-8"
    if response_format == "verbose_json":
        segments = [{k: v for k, v in s.items() if k != "tokens"} for s in result.get("segments", [])]
        body = {"task": "transcribe", "language": result.get("language", "en"), "duration": round(duration, 3),
                "text": result["text"].strip(), "segments": segments}
        return json.dumps(body, ensure_ascii=False, default=_json_default), "application/json"
    return json.dumps({"text": result["text"].strip()}, ensure_ascii=False), "application/json"


# --------------------------------------------------------------------------- app
def create_app(config: Optional[ServerConfig] = None, model=None):
    """Build the FastAPI app. ``model`` may be passed in (tests); otherwise it is loaded
    from ``config.model_path`` at startup."""
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import JSONResponse, PlainTextResponse, Response

    cfg = config or ServerConfig.from_env()
    metrics = Metrics()
    state = {"model": model, "error": None}
    sem = asyncio.Semaphore(cfg.max_concurrency)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if state["model"] is None:
            if not cfg.model_path:
                state["error"] = "COMPASS_MODEL is not set"
                log.error(state["error"])
            else:
                try:
                    state["model"] = await asyncio.get_running_loop().run_in_executor(None, _load_model, cfg)
                except Exception as e:  # keep serving /healthz; /readyz reports the failure
                    state["error"] = f"model load failed: {e}"
                    log.exception("model load failed")
        yield

    app = FastAPI(title="Compass STT", version=_version(), docs_url="/docs", redoc_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def _request_id(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response

    def _check_auth(request: Request) -> None:
        if not cfg.api_keys:
            return
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not any(secrets.compare_digest(token, k) for k in cfg.api_keys):
            raise HTTPException(status_code=401, detail="invalid or missing API key",
                                headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        body = {"error": {"message": exc.detail, "type": _error_type(exc.status_code),
                          "request_id": getattr(request.state, "request_id", None)}}
        return JSONResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz():
        if state["model"] is None:
            return JSONResponse({"status": "not_ready", "error": state["error"]}, status_code=503)
        return {"status": "ready", "model": os.path.basename(cfg.model_path) or "in-memory"}

    @app.get("/metrics")
    async def prom_metrics():
        return PlainTextResponse(metrics.render(state["model"] is not None),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def list_models(request: Request):
        _check_auth(request)
        return {"object": "list", "data": [{"id": "compass-stt", "object": "model", "owned_by": "compass-stt"}]}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        request: Request,
        file: UploadFile = File(...),
        model: str = Form("compass-stt"),
        response_format: str = Form("json"),
        language: Optional[str] = Form(None),
        prompt: Optional[str] = Form(None),
        temperature: Optional[float] = Form(None),
        beam_size: Optional[int] = Form(None),
        timestamps: bool = Form(True),
    ):
        t0 = time.time()
        rid = request.state.request_id
        status, audio_s, infer_s = 500, 0.0, 0.0
        try:
            _check_auth(request)
            if state["model"] is None:
                raise HTTPException(503, f"model not ready: {state['error'] or 'loading'}")
            if response_format not in RESPONSE_FORMATS:
                raise HTTPException(400, f"response_format must be one of {', '.join(RESPONSE_FORMATS)}")
            if language not in (None, "", "en"):
                raise HTTPException(400, "only English ('en') is supported by this model")
            if beam_size is not None and not 1 <= beam_size <= 16:
                raise HTTPException(400, "beam_size must be between 1 and 16")
            if temperature is not None and not 0.0 <= temperature <= 1.0:
                raise HTTPException(400, "temperature must be between 0 and 1")

            data = await _read_limited(file, int(cfg.max_upload_mb * 1024 * 1024))
            audio = await asyncio.get_running_loop().run_in_executor(None, _decode_audio, data, file.filename)
            audio_s = len(audio) / 16000.0
            if audio_s < 0.05:
                raise HTTPException(400, "audio is empty or could not be decoded")
            if audio_s > cfg.max_audio_seconds:
                raise HTTPException(413, f"audio is {audio_s:.0f}s; the limit is {cfg.max_audio_seconds:.0f}s")

            if metrics.queued >= cfg.max_queue and sem.locked():
                raise HTTPException(503, "server busy, retry later")
            metrics.queued += 1
            try:
                await asyncio.wait_for(sem.acquire(), timeout=cfg.request_timeout)
            except asyncio.TimeoutError:
                raise HTTPException(503, "server busy, retry later")
            finally:
                metrics.queued -= 1
            metrics.in_flight += 1
            try:
                opts = dict(beam_size=beam_size or cfg.beam_size, initial_prompt=prompt or None,
                            without_timestamps=not timestamps or response_format in ("json", "text"),
                            temperature=(temperature,) if temperature is not None else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
                ti = time.time()
                fut = asyncio.get_running_loop().run_in_executor(None, _run, state["model"], audio, opts)
                try:
                    result = await asyncio.wait_for(asyncio.shield(fut), timeout=cfg.request_timeout - (ti - t0))
                except asyncio.TimeoutError:
                    # the worker thread cannot be interrupted; keep the slot until it really finishes
                    fut.add_done_callback(lambda _f: sem.release())
                    metrics.in_flight -= 1
                    raise HTTPException(504, "transcription timed out")
                infer_s = time.time() - ti
                metrics.in_flight -= 1
                sem.release()
            except HTTPException:
                raise
            except Exception:
                metrics.in_flight -= 1
                sem.release()
                raise

            body, media = format_result(result, response_format, audio_s)
            status = 200
            log.info(json.dumps({"event": "transcribe", "request_id": rid, "status": 200,
                                 "audio_s": round(audio_s, 2), "infer_s": round(infer_s, 3),
                                 "rtf": round(infer_s / max(audio_s, 1e-6), 4), "format": response_format}))
            return Response(content=body, media_type=media)
        except HTTPException as e:
            status = e.status_code
            log.warning(json.dumps({"event": "transcribe", "request_id": rid, "status": status, "error": e.detail}))
            raise
        except Exception as e:
            log.exception(json.dumps({"event": "transcribe", "request_id": rid, "status": 500}))
            raise HTTPException(500, f"internal error: {type(e).__name__}") from e
        finally:
            metrics.observe(status, time.time() - t0, audio_s if status == 200 else 0.0, infer_s)

    return app


def _json_default(o):
    if hasattr(o, "item"):  # numpy / torch scalars
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def _error_type(status: int) -> str:
    return {400: "invalid_request_error", 401: "authentication_error", 413: "request_too_large",
            503: "server_busy", 504: "timeout"}.get(status, "server_error")


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("compass-stt")
    except Exception:
        return "0"


def _load_model(cfg: ServerConfig):
    from . import load_model

    t = time.time()
    device = cfg.device or ("cpu" if cfg.quantize else None)
    model = load_model(cfg.model_path, device, quantize=cfg.quantize)
    log.info(json.dumps({"event": "model_loaded", "path": cfg.model_path, "device": str(model.device), "quantize": cfg.quantize,
                         "params_m": round(model.num_parameters() / 1e6, 2), "seconds": round(time.time() - t, 2)}))
    return model


async def _read_limited(file, limit: int) -> bytes:
    from fastapi import HTTPException

    chunks, total = [], 0
    while True:
        chunk = await file.read(1 << 20)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, f"upload exceeds {limit // (1024 * 1024)} MB")
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(400, "empty upload")
    return b"".join(chunks)


def _decode_audio(data: bytes, filename: Optional[str]) -> np.ndarray:
    """Decode uploaded bytes to 16 kHz mono float32 (soundfile, else ffmpeg via a temp file)."""
    from fastapi import HTTPException

    from .audio import load_audio

    suffix = os.path.splitext(filename or "")[1][:10] or ".bin"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return load_audio(path)
    except Exception as e:
        raise HTTPException(400, f"could not decode audio: {str(e)[:200]}") from e
    finally:
        try:
            os.remove(path)
        except OSError:
            pass



def _run(model, audio: np.ndarray, opts: dict) -> dict:
    import torch

    from .transcribe import transcribe

    with torch.inference_mode():
        return transcribe(model, audio, verbose=False, language="en",
                          fp16=str(getattr(model, "device", "cpu")).startswith("cuda"), **opts)


# --------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Serve Compass STT over HTTP (OpenAI-compatible).")
    p.add_argument("--model", default=None, help="checkpoint path (default: $COMPASS_MODEL)")
    p.add_argument("--device", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1, help="processes, each with its own model copy")
    p.add_argument("--log-level", default=os.environ.get("COMPASS_LOG_LEVEL", "INFO"))
    args = p.parse_args(argv)
    if args.model:
        os.environ["COMPASS_MODEL"] = args.model
    if args.device:
        os.environ["COMPASS_DEVICE"] = args.device
    if not os.environ.get("COMPASS_MODEL"):
        p.error("set --model or COMPASS_MODEL")
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    import uvicorn

    uvicorn.run("compass_stt.server:app_factory", factory=True, host=args.host, port=args.port,
                workers=args.workers, log_level=args.log_level.lower(), proxy_headers=True)


def app_factory():
    return create_app(ServerConfig.from_env())


if __name__ == "__main__":
    main()
