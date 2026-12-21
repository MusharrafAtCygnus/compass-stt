import pickle

import pytest
import torch

from compass_stt import load_model, save_checkpoint
from compass_stt.decoding import DecodingOptions, decode


class _Payload:  # stands in for an arbitrary pickled object in a tampered checkpoint
    pass


def test_roundtrip_and_int8(model, tmp_path):
    path = str(tmp_path / "m.pt")
    save_checkpoint(model, path)
    fp32 = load_model(path, "cpu")
    q = load_model(path, "cpu", quantize="int8")
    assert not any(type(m).__name__ == "Linear" and m.__module__.startswith("compass_stt") for m in q.modules())

    torch.manual_seed(0)
    mel = torch.randn(2, model.dims.n_mels, 300)
    lengths = torch.tensor([300, 220])
    with torch.no_grad():
        a, _, ca = fp32.embed_audio(mel, lengths, return_ctc=True)
        b, _, cb = q.embed_audio(mel, lengths, return_ctc=True)
    # int8 is approximate but must stay close to the fp32 model
    assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.98
    assert torch.nn.functional.cosine_similarity(ca.flatten(), cb.flatten(), dim=0) > 0.98

    res = decode(q, mel, DecodingOptions(without_timestamps=True, beam_size=2), mel_lengths=lengths)
    assert len(res) == 2 and all(isinstance(r.text, str) for r in res)


def test_quantize_rejects_gpu_and_unknown(model, tmp_path):
    path = str(tmp_path / "m.pt")
    save_checkpoint(model, path)
    with pytest.raises(ValueError):
        load_model(path, "cpu", quantize="int4")
    with pytest.raises(ValueError):
        load_model(path, "cuda", quantize="int8")


def test_refuses_checkpoint_with_pickled_objects(model, tmp_path):
    path = str(tmp_path / "evil.pt")
    save_checkpoint(model, path, extra={"payload": _Payload()})
    with pytest.raises(pickle.UnpicklingError):
        load_model(path, "cpu")
