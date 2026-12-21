import torch


def test_forward_shapes(model, tokenizer):
    mel = torch.randn(2, 80, 200)
    tokens = torch.randint(0, tokenizer.n_text_tokens, (2, 7))
    logits = model(mel, tokens, torch.tensor([200, 150]))
    assert logits.shape == (2, 7, tokenizer.n_vocab)


def test_kv_cache_matches_full_forward(model, tokenizer):
    mel = torch.randn(1, 80, 120)
    tokens = torch.randint(0, tokenizer.n_text_tokens, (1, 9))
    xa, mask = model.embed_audio(mel)
    full = model.logits(tokens, xa, mask)
    cache = {}
    parts = [model.logits(tokens[:, :4], xa, mask, cache)]
    for i in range(4, 9):
        parts.append(model.logits(tokens[:, i : i + 1], xa, mask, cache))
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-4)


def test_padding_does_not_change_outputs(model, tokenizer):
    torch.manual_seed(1)
    mel = torch.randn(1, 80, 100)
    tokens = torch.randint(0, tokenizer.n_text_tokens, (1, 5))
    alone = model(mel, tokens)
    padded = torch.cat([mel, torch.zeros(1, 80, 60)], dim=-1)
    batch = model(torch.cat([padded, torch.randn(1, 80, 160)]), tokens.repeat(2, 1), torch.tensor([100, 160]))
    assert torch.allclose(alone[0], batch[0], atol=2e-3)


def test_ctc_head(model):
    xa, mask, ctc = model.embed_audio(torch.randn(1, 80, 100), return_ctc=True)
    assert ctc.shape == (1, 50, model.dims.n_ctc_vocab)
