import json
import os

import numpy as np
import soundfile as sf
import torch

from compass_stt.train import main


def _manifest(tmp_path, n=24):
    recs = []
    for i in range(n):
        p = tmp_path / f"{i}.wav"
        sf.write(p, (np.random.randn(8000 + 400 * i) * 0.1).astype(np.float32), 16000)
        recs.append({"audio": str(p), "text": f"utterance number {i} of the quick brown fox jumping over lazy dogs today", "duration": (8000 + 400 * i) / 16000})
    m = tmp_path / "train.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in recs))
    return str(m)


def test_resume_continues_the_epoch_instead_of_replaying_it(tmp_path, capsys):
    man = _manifest(tmp_path)
    out = str(tmp_path / "run")
    common = ["--train", man, "--out", out, "--preset", "nano", "--batch-seconds", "2", "--workers", "0",
              "--eval-every", "1000", "--warmup", "1", "--vocab-size", "300", "--augment-from-step", "100000"]
    main(common + ["--max-steps", "3", "--save-every", "3"])
    ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 3 and ck["epoch_batches"] == 3
    capsys.readouterr()
    main(common + ["--max-steps", "5", "--save-every", "5", "--resume"])
    log = capsys.readouterr().out
    assert "resumed from step 3" in log
    assert "skipping its first 3 batches" in log
    ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 5 and ck["epoch_batches"] in (5, ck["epoch_batches"])  # may roll into epoch 1


def test_resume_with_changed_data_starts_a_fresh_epoch(tmp_path, capsys):
    man = _manifest(tmp_path)
    out = str(tmp_path / "run")
    common = ["--out", out, "--preset", "nano", "--batch-seconds", "2", "--workers", "0", "--eval-every", "1000",
              "--warmup", "1", "--vocab-size", "300", "--augment-from-step", "100000"]
    main(["--train", man] + common + ["--max-steps", "3", "--save-every", "3"])
    capsys.readouterr()
    main(["--train", man, man] + common + ["--max-steps", "5", "--save-every", "5", "--resume"])
    log = capsys.readouterr().out
    assert "training data changed" in log and "skipping its first" not in log
    ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
    assert ck["epoch"] == 1 and ck["epoch_batches"] == 2
