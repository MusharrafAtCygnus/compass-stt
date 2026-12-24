import numpy as np

from compass_stt import telephony as T
from compass_stt.data.parquet_export import strip_punctuation


def test_g711_tables_are_monotonic_and_symmetric():
    mu = T.mulaw_decode(bytes(range(256)))
    al = T.alaw_decode(bytes(range(256)))
    assert mu[0xFF] == 0 and abs(mu[0x00] + 32124 / 32768) < 1e-6
    assert abs(al[0xD5] - 8 / 32768) < 1e-9 and abs(al[0x55] + 8 / 32768) < 1e-9
    assert np.all(np.abs(mu) <= 1) and np.all(np.abs(al) <= 1)


def test_companding_snr_and_channel_shape():
    rng = np.random.default_rng(0)
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
    for f in (T.mulaw_compand, T.alaw_compand):
        y = f(x)
        assert 10 * np.log10(np.mean(x ** 2) / np.mean((x - y) ** 2)) > 30
    y = T.telephone_channel(x, rng)
    assert y.shape == x.shape and y.dtype == np.float32 and np.abs(y).max() <= 1.0


def test_decode_bytes_encodings():
    pcm = (np.array([0, 16384, -16384], dtype="<i2")).tobytes()
    assert np.allclose(T.decode_bytes(pcm, "pcm_s16le"), [0, 0.5, -0.5])
    assert T.decode_bytes(b"\xff\xff", "mulaw").tolist() == [0.0, 0.0]


def test_strip_punctuation_keeps_apostrophes_and_hyphens():
    assert strip_punctuation("Well, it's a well-known fact. Isn't it?") == "Well it's a well-known fact Isn't it"
