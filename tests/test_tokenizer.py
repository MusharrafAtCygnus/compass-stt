def test_roundtrip(tokenizer):
    text = "Hello world, this is a test."
    ids = tokenizer.encode(" " + text)
    assert tokenizer.decode(ids).strip() == text


def test_unseen_characters_via_byte_fallback(tokenizer):
    text = "Zebra Ωmega"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_layout(tokenizer):
    n = tokenizer.n_text_tokens
    assert tokenizer.eot == n
    assert tokenizer.sot == n + 1
    assert tokenizer.timestamp_begin == tokenizer.no_timestamps + 1
    assert tokenizer.n_vocab == tokenizer.timestamp_begin + 1501
    en = tokenizer.with_options(language="en", task="transcribe")
    assert en.sot_sequence == (tokenizer.sot, tokenizer.to_language_token("en"), tokenizer.transcribe)


def test_timestamps(tokenizer):
    t = tokenizer.timestamp_token(1.0)
    assert t - tokenizer.timestamp_begin == 50
    toks = [t] + tokenizer.encode(" Hi") + [tokenizer.timestamp_token(1.5)]
    assert tokenizer.decode_with_timestamps(toks).startswith("<|1.00|>")
    assert tokenizer.decode(toks).strip() == "Hi"


def test_suppression_keeps_word_internal_hyphen(tokenizer):
    ids = set(tokenizer.non_speech_tokens)
    for t in tokenizer.encode("a well-known fact, isn't it"):
        assert t not in ids
