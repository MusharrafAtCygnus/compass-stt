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
