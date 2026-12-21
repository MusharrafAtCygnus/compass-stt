import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from compass_stt.model import CompassSTT, ModelDimensions  # noqa: E402
from compass_stt.tokenizer import Tokenizer, train_sentencepiece  # noqa: E402

TEXT = [
    "The quick brown fox jumps over the lazy dog.", "Hello world, this is a test.",
    "Speech recognition converts audio into text.", "I paid 25 dollars for the book.",
    "She sells sea shells by the sea shore.", "How much wood would a woodchuck chuck?",
    "Numbers like 1, 2, 3 and 42 should work.", "Transformers use attention layers.",
] * 20


@pytest.fixture(scope="session")
def tokenizer(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    path = train_sentencepiece(TEXT, str(d / "sp"), vocab_size=320)
    return Tokenizer.from_file(path, languages=("en", "de"))


@pytest.fixture(scope="session")
def model(tokenizer):
    torch.manual_seed(0)
    dims = ModelDimensions(n_audio_state=64, n_audio_head=2, n_audio_layer=2, n_text_state=64, n_text_head=2,
                           n_text_layer=2, n_vocab=tokenizer.n_vocab, n_ctc_vocab=tokenizer.n_text_tokens + 1,
                           conv_kernel=5)
    m = CompassSTT(dims).eval()
    m.tokenizer = tokenizer
    return m
