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
``COMPASS_MAX_STREAMS``        16          concurrent ``/v1/audio/stream`` connections
``COMPASS_STREAM_THREADS``     4           worker threads decoding streams
``COMPASS_STREAM_IDLE_S``      30          close a stream that sends nothing for this long
``COMPASS_MAX_STREAM_S``       14400       maximum audio per stream (4 h)
=============================  ==========  ===================================================

Real-time streaming (voice agents, live calls) is a WebSocket at ``/v1/audio/stream``::

    ws://host:8000/v1/audio/stream?sample_rate=8000&encoding=mulaw&partials=true

Send audio as binary frames (raw samples in ``encoding``), or as text frames
``{"type": "audio", "audio": "<base64>"}``, or Twilio Media Streams messages
(``{"event": "media", "media": {"payload": ...}}``, forwarded unchanged). Send
``{"type": "flush"}`` to finalise the current utterance and ``{"type": "close"}``
(or Twilio's ``stop``) to end. The server sends ``ready``, then ``speech_start`` /
``partial`` / ``final`` events (see :mod:`compass_stt.streaming`), and ``closed``.
Query parameters: ``sample_rate`` (8000/16000/...), ``encoding`` (``pcm_s16le``,
``mulaw``, ``alaw``, ``float32``), ``partials``, ``endpoint_ms``, ``beam_size``,
``prompt`` (domain words). Auth: ``Authorization: Bearer`` header, or ``?token=`` for
clients that cannot set headers.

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
    max_streams: int = 16
    stream_threads: int = 4
    stream_idle_s: float = 30.0
    max_stream_s: float = 14400.0
    lm_path: str = ""  # optional fusion LM (compass_stt.lm)
    lm_weight: Optional[float] = None
    lm_bonus: Optional[float] = None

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
            max_streams=max(1, _env_int("COMPASS_MAX_STREAMS", 16)),
            stream_threads=max(1, _env_int("COMPASS_STREAM_THREADS", 4)),
            stream_idle_s=_env_float("COMPASS_STREAM_IDLE_S", 30.0),
            max_stream_s=_env_float("COMPASS_MAX_STREAM_S", 14400.0),
            lm_path=os.environ.get("COMPASS_LM", ""),
            lm_weight=float(os.environ["COMPASS_LM_WEIGHT"]) if os.environ.get("COMPASS_LM_WEIGHT") else None,
            lm_bonus=float(os.environ["COMPASS_LM_BONUS"]) if os.environ.get("COMPASS_LM_BONUS") else None,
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
        self.streams_active = 0
        self.stream_finals = 0
        self.stream_audio_seconds = 0.0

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
                "# HELP compass_stt_streams_active Open real-time streams.",
                "# TYPE compass_stt_streams_active gauge",
                f"compass_stt_streams_active {self.streams_active}",
                "# HELP compass_stt_stream_finals_total Final transcripts sent on streams.",
                "# TYPE compass_stt_stream_finals_total counter",
                f"compass_stt_stream_finals_total {self.stream_finals}",
                "# HELP compass_stt_stream_audio_seconds_total Seconds of audio received on closed streams.",
                "# TYPE compass_stt_stream_audio_seconds_total counter",
                f"compass_stt_stream_audio_seconds_total {self.stream_audio_seconds:.3f}",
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
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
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

    def _authorized(headers, query=None) -> bool:
        if not cfg.api_keys:
            return True
        auth = headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not token and query is not None:
            token = query.get("token", "")
        return any(secrets.compare_digest(token, k) for k in cfg.api_keys)

    def _check_auth(request: Request) -> None:
        if not _authorized(request.headers):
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

    from concurrent.futures import ThreadPoolExecutor

    stream_pool = ThreadPoolExecutor(max_workers=cfg.stream_threads, thread_name_prefix="stream")
    streams = {"active": 0, "total": 0}

    @app.websocket("/v1/audio/stream")
    async def stream(ws: WebSocket):
        await _stream_session(ws, cfg, state, metrics, streams, stream_pool, _authorized)

    return app


async def _stream_session(ws, cfg: "ServerConfig", state: dict, metrics: "Metrics", streams: dict, pool,
                          authorized) -> None:
    import base64

    from starlette.websockets import WebSocketDisconnect

    from .streaming import StreamingConfig, StreamingTranscriber

    q = ws.query_params
    if not authorized(ws.headers, q):
        await ws.close(code=1008, reason="invalid or missing API key")
        return
    if state["model"] is None:
        await ws.close(code=1013, reason="model not ready")
        return
    if streams["active"] >= cfg.max_streams:
        await ws.close(code=1013, reason="too many streams, retry later")
        return

    def _bool(v: Optional[str], default: bool) -> bool:
        return default if v is None else v.lower() in ("1", "true", "yes", "on")

    try:
        scfg = StreamingConfig(
            sample_rate=int(q.get("sample_rate", 16000)), encoding=q.get("encoding", "pcm_s16le"),
            partials=_bool(q.get("partials"), True), endpoint_ms=int(q.get("endpoint_ms", 600)),
            beam_size=max(1, min(16, int(q.get("beam_size", cfg.beam_size)))), prompt=q.get("prompt") or None)
        st = StreamingTranscriber(state["model"], scfg)
    except (ValueError, TypeError) as e:
        await ws.accept()
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close(code=1003)
        return

    await ws.accept()
    sid = uuid.uuid4().hex
    streams["active"] += 1
    streams["total"] += 1
    metrics.streams_active = streams["active"]
    loop = asyncio.get_running_loop()
    t0 = time.time()
    log.info(json.dumps({"event": "stream_open", "session_id": sid, "sample_rate": scfg.sample_rate,
                         "encoding": scfg.encoding}))
    await ws.send_json({"type": "ready", "session_id": sid, "sample_rate": scfg.sample_rate,
                        "encoding": scfg.encoding, "partials": scfg.partials})
    work: "asyncio.Queue" = asyncio.Queue()
    reason = "client closed"

    async def worker():
        while True:
            item = await work.get()
            if item is None:
                return
            kind, payload = item
            fn = st.flush if kind == "flush" else (lambda p=payload: st.feed(p))
            events = await loop.run_in_executor(pool, fn)
            for e in events:
                if e["type"] == "final":
                    metrics.stream_finals += 1
                await ws.send_json(e)

    task = asyncio.create_task(worker())
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=cfg.stream_idle_s)
            except asyncio.TimeoutError:
                reason = "idle timeout"
                break
            if msg.get("type") == "websocket.disconnect":
                reason = "client disconnected"
                break
            data = msg.get("bytes")
            if data is None and msg.get("text") is not None:
                try:
                    m = json.loads(msg["text"])
                except ValueError:
                    await ws.send_json({"type": "error", "message": "text frames must be JSON"})
                    continue
                kind = m.get("type") or m.get("event")
                if kind == "audio":
                    data = base64.b64decode(m.get("audio", ""))
                elif kind == "media":  # Twilio Media Streams
                    data = base64.b64decode((m.get("media") or {}).get("payload", ""))
                elif kind == "flush":
                    await work.put(("flush", None))
                    continue
                elif kind in ("close", "stop"):
                    reason = "client close"
                    break
                else:  # Twilio "connected"/"start"/"mark" etc.
                    continue
            if data:
                if st.stats["audio_s"] > cfg.max_stream_s:
                    reason = "stream too long"
                    break
                await work.put(("audio", data))
                backlog = work.qsize() * (len(data) / max(1, scfg.sample_rate * (1 if scfg.encoding in
                                                                                  ("mulaw", "ulaw", "alaw") else 2)))
                if backlog > 30:
                    reason = "server overloaded"
                    break
        await work.put(("flush", None))
        await work.put(None)
        await task
        await ws.send_json({"type": "closed", "reason": reason, "audio_s": round(st.stats["audio_s"], 2),
                            "finals": int(st.stats["finals"])})
        await ws.close()
    except WebSocketDisconnect:
        task.cancel()
    except Exception:
        task.cancel()
        log.exception(json.dumps({"event": "stream_error", "session_id": sid}))
        with contextlib.suppress(Exception):
            await ws.close(code=1011)
    finally:
        streams["active"] -= 1
        metrics.streams_active = streams["active"]
        metrics.stream_audio_seconds += st.stats["audio_s"]
        log.info(json.dumps({"event": "stream_close", "session_id": sid, "reason": reason,
                             "audio_s": round(st.stats["audio_s"], 2), "decode_s": round(st.stats["decode_s"], 3),
                             "finals": int(st.stats["finals"]), "wall_s": round(time.time() - t0, 2)}))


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
    if cfg.lm_path:
        from .lm import DEFAULT_LM_BONUS, DEFAULT_LM_WEIGHT, attach_lm
        attach_lm(model, cfg.lm_path, DEFAULT_LM_WEIGHT if cfg.lm_weight is None else cfg.lm_weight,
                  DEFAULT_LM_BONUS if cfg.lm_bonus is None else cfg.lm_bonus)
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
    p.add_argument("--lm", default=None, help="fusion language model (default: $COMPASS_LM)")
    args = p.parse_args(argv)
    if args.lm:
        os.environ["COMPASS_LM"] = args.lm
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
