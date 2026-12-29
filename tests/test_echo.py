import json
import os
import time

import torch

from compass_stt.train import echo_iter, main
from tests.test_train_resume import _manifest


def _slow(n, delay):
    for i in range(n):
        time.sleep(delay)
        yield i


def test_echo_off_yields_each_batch_once():
    assert list(echo_iter(range(5), {}, 1)) == [(i, True) for i in range(5)]


def test_echo_repeats_only_while_waiting_and_never_skips_or_reorders():
    timing = {}
    out = []
    for b, fresh in echo_iter(_slow(6, 0.05), timing, 3):
        out.append((b, fresh))
        time.sleep(0.01)  # a "GPU step" much faster than loading: echoes fill the gap
    fresh = [b for b, f in out if f]
    assert fresh == list(range(6))
    for b in range(6):
        assert 1 <= sum(1 for x, _ in out if x == b) <= 3
    assert any(not f for _, f in out)


def test_echo_spreads_over_a_burst_of_batches():
    def bursty():
        for burst in range(3):
            time.sleep(0.1)
            for j in range(4):
                yield burst * 4 + j
    out = list(echo_iter(bursty(), {}, 3, pool=8))
    assert [b for b, f in out if f] == list(range(12))
    uses = {b: sum(1 for x, _ in out if x == b) for b in range(12)}
    assert all(1 <= u <= 3 for u in uses.values())
    assert sum(1 for u in uses.values() if u > 1) >= 4  # repeats are not all on the last batch


def test_echo_is_not_used_when_data_is_ready():
    out = list(echo_iter(range(50), {}, 3))
    assert [b for b, f in out if f] == list(range(50))


def test_echo_reraises_loader_errors():
    def bad():
        yield 0
        raise RuntimeError("broken file")
    try:
        list(echo_iter(bad(), {}, 3))
    except RuntimeError as e:
        assert "broken file" in str(e)
    else:
        raise AssertionError("error was swallowed")


def test_training_with_echo_keeps_epoch_position_in_fresh_batches(tmp_path):
    man = _manifest(tmp_path)
    out = str(tmp_path / "run")
    main(["--train", man, "--out", out, "--preset", "nano", "--batch-seconds", "2", "--workers", "0",
          "--eval-every", "1000", "--warmup", "1", "--vocab-size", "300", "--augment-from-step", "100000",
          "--max-steps", "6", "--save-every", "6", "--max-echo", "3", "--log-every", "1"])
    ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu", weights_only=False)
    assert ck["step"] == 6 and 2 <= ck["epoch_batches"] <= 6
    recs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl")) if '"step"' in l and "eval" not in l]
    assert all("echo_frac" in r for r in recs)
