import io
import json

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from compass_stt.server import ServerConfig, create_app  # noqa: E402


def _wav(seconds: float = 1.0, sr: int = 16000) -> bytes:
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    x = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _client(model, **cfg):
    return TestClient(create_app(ServerConfig(beam_size=1, **cfg), model=model))


def _post(c, data=None, files=None, headers=None):
    files = files or {"file": ("clip.wav", _wav(), "audio/wav")}
    form = {"temperature": "0", "beam_size": "1"}
    form.update(data or {})
    return c.post("/v1/audio/transcriptions", data=form, files=files, headers=headers or {})


def test_health_ready_metrics(model):
    with _client(model) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/readyz").status_code == 200
        r = _post(c)
        assert r.status_code == 200, r.text
        assert "x-request-id" in r.headers
        m = c.get("/metrics").text
        assert 'compass_stt_requests_total{status="200"} 1' in m
        assert "compass_stt_model_loaded 1" in m


@pytest.mark.parametrize("fmt", ["json", "text", "srt", "vtt", "verbose_json"])
def test_response_formats(model, fmt):
    with _client(model) as c:
        r = _post(c, data={"response_format": fmt})
        assert r.status_code == 200, r.text
        if fmt == "json":
            assert set(r.json()) == {"text"}
        elif fmt == "verbose_json":
            body = r.json()
            assert body["task"] == "transcribe" and abs(body["duration"] - 1.0) < 0.01
            assert isinstance(body["segments"], list)
            json.dumps(body)
        elif fmt == "vtt":
            assert r.text.startswith("WEBVTT")
        else:
            assert isinstance(r.text, str)


def test_auth(model):
    with _client(model, api_keys=["s3cret"]) as c:
        assert _post(c).status_code == 401
        assert _post(c, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert _post(c, headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/healthz").status_code == 200  # probes stay open


def test_limits_and_validation(model):
    with _client(model, max_upload_mb=0.01, max_audio_seconds=0.5) as c:
        r = _post(c)  # ~32 KB upload > 10 KB limit
        assert r.status_code == 413 and r.json()["error"]["type"] == "request_too_large"
    with _client(model, max_audio_seconds=0.5) as c:
        assert _post(c).status_code == 413  # 1 s audio > 0.5 s limit
    with _client(model) as c:
        assert _post(c, data={"response_format": "docx"}).status_code == 400
        assert _post(c, data={"language": "de"}).status_code == 400
        assert _post(c, data={"beam_size": "99"}).status_code == 400
        bad = {"file": ("x.wav", b"not audio at all" * 10, "audio/wav")}
        assert _post(c, files=bad).status_code == 400
        empty = {"file": ("x.wav", b"", "audio/wav")}
        assert _post(c, files=empty).status_code == 400


def test_not_ready_without_model():
    with TestClient(create_app(ServerConfig(model_path=""))) as c:
        assert c.get("/healthz").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503 and "COMPASS_MODEL" in r.json()["error"]
        assert _post(c).status_code == 503


def test_loads_checkpoint_from_disk(model, tmp_path):
    from compass_stt import save_checkpoint

    path = tmp_path / "m.pt"
    save_checkpoint(model, str(path))
    with TestClient(create_app(ServerConfig(model_path=str(path), device="cpu", beam_size=1))) as c:
        assert c.get("/readyz").status_code == 200
        assert _post(c).status_code == 200


# ----------------------------------------------------------------------------- streaming
def _speech_like(seconds: float, sr: int) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def _stream_audio(sr: int) -> np.ndarray:
    quiet = np.zeros(int(0.8 * sr), np.float32)
    return np.concatenate([quiet, _speech_like(1.0, sr), quiet, _speech_like(0.8, sr), quiet])


def test_stream_pcm16(model):
    with _client(model) as c, c.websocket_connect("/v1/audio/stream?sample_rate=16000&encoding=pcm_s16le") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["sample_rate"] == 16000
        pcm = (_stream_audio(16000) * 32767).astype("<i2").tobytes()
        for i in range(0, len(pcm), 640):  # 20 ms frames
            ws.send_bytes(pcm[i:i + 640])
        ws.send_json({"type": "close"})
        events = []
        while True:
            e = ws.receive_json()
            events.append(e)
            if e["type"] == "closed":
                break
        starts = [e for e in events if e["type"] == "speech_start"]
        assert len(starts) == 2, events  # two bursts separated by silence
        assert all(0.4 < s["start"] < 3.2 for s in starts)  # includes 300 ms pre-roll
        assert events[-1]["audio_s"] > 3.0
        assert "compass_stt_stream_audio_seconds_total" in c.get("/metrics").text


def test_stream_twilio_mulaw(model):
    import base64

    from compass_stt.telephony import mulaw_decode

    x = _stream_audio(8000)
    # encode with the inverse of the bit-exact decode table
    table = mulaw_decode(bytes(range(256)))
    codes = np.abs(table[None, :] - x[:, None]).argmin(axis=1).astype(np.uint8).tobytes()
    with _client(model) as c, c.websocket_connect("/v1/audio/stream?sample_rate=8000&encoding=mulaw") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_text(json.dumps({"event": "connected"}))
        for i in range(0, len(codes), 160):
            ws.send_text(json.dumps({"event": "media", "media": {"payload": base64.b64encode(codes[i:i + 160]).decode()}}))
        ws.send_text(json.dumps({"event": "stop"}))
        types = []
        while True:
            e = ws.receive_json()
            types.append(e["type"])
            if e["type"] == "closed":
                break
        assert types.count("speech_start") == 2


def test_stream_auth_and_bad_params(model):
    from starlette.websockets import WebSocketDisconnect

    with _client(model, api_keys=["k1"]) as c:
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/v1/audio/stream") as ws:
                ws.receive_json()
        with c.websocket_connect("/v1/audio/stream?token=k1") as ws:
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "close"})
        with c.websocket_connect("/v1/audio/stream?token=k1&encoding=opus") as ws:
            assert ws.receive_json()["type"] == "error"
