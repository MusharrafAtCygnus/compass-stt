# Compass STT `tiny`: LibriSpeech-100 results

First real (non-synthetic) training run of the `tiny` preset, compared with OpenAI Whisper on the same
utterances, the same text normaliser and the same decoding settings.

## Setup

| | |
|---|---|
| Model | Compass `tiny`: Conformer-style encoder, shallow Transformer decoder, joint CTC (0.3) + attention, 1,024-piece SentencePiece BPE, **27 M parameters** |
| Training data | LibriSpeech `train-clean-100` only: 28,539 utterances, **100.6 h**, 251 speakers |
| Hardware | one RTX 3090 (24 GB), Windows 11, i5-14490F |
| Schedule | 5 h of training (time-based cosine schedule), peak LR 1e-3, warm-up 1,000 steps, 600 s of audio per batch, EMA weights |
| Augmentation | clean audio for the first 3,000 steps, then speed, gain, noise, reverb, telephone band, SpecAugment and 30 % multi-utterance concatenation |
| Steps | 44,326 (~55 epochs) |
| Checkpoint | `best.pt`: EMA weights at step 36,000 (best dev WER, 300 dev-clean utterances, greedy) |

## Test results

Beam size 5, no language model, `compass_stt.normalizers.EnglishTextNormalizer` for every system.
Whisper: `openai-whisper` 20250625, fp16, `language="en"`, `without_timestamps=True`, batches of 16.
Clips longer than 30 s are excluded (2,611 of 2,620 test-clean, 2,932 of 2,939 test-other utterances).

| WER (%) | test-clean | test-other | params | training audio |
|---|---|---|---|---|
| **Compass `tiny`** | **9.15** | **23.34** | 27 M | 100 h |
| Whisper tiny.en | 5.08 | 12.21 | 39 M | ~438,000 h |
| Whisper base.en | 3.95 | 9.36 | 74 M | ~438,000 h |

Whisper makes 1.8–2.5× fewer errors. The gap is a data gap: Whisper's English models saw roughly 4,000× more
audio and far more speakers and recording conditions, which is why the gap is widest on `test-other`.
This run does **not** show Compass matching Whisper; it shows the pipeline producing a working model from
100 h of data. More (and more varied) data is the next step, not code changes.

## Speed

Same GPU, beam size 5, batches of 16 (real-time factor = processing time / audio duration; lower is faster):

| RTF | test-clean | test-other |
|---|---|---|
| **Compass `tiny`** | **0.0061** | **0.0212** |
| Whisper tiny.en | 0.0352 | 0.0378 |
| Whisper base.en | 0.0350 | 0.0368 |

Compass decodes test-clean ~5.7× faster than either Whisper model: it does not pad every clip to 30 s and its
decoder is shallow. On `test-other` its advantage shrinks (more decoding steps on harder audio), but it is still faster.

CPU, 4 threads, greedy, 300 test-clean utterances:

| | WER | RTF |
|---|---|---|
| fp32 | 9.00 % | 0.0178 |
| int8 (`--quantize int8`) | 8.94 % | 0.0164 |

Dynamic int8 costs no accuracy here but is only ~8 % faster: in a model this small much of the CPU time is in
convolutions and attention, which dynamic quantisation leaves in fp32.

## Training curve

Dev WER (300 dev-clean utterances, greedy, EMA weights):

| step | 1k | 2k | 3k | 4k | 6k | 8k | 10k | 14k | 18k | 22k | 26k | 30k | 36k | 44k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WER % | 120.4 | 40.3 | 29.7 | 25.0 | 19.5 | 18.0 | 14.2 | 12.1 | 10.8 | 10.2 | 9.0 | 9.2 | **8.95** | 9.1 |

The dev curve was flat (9.0–9.3 %) for the last ~15,000 steps, so longer training on the same 100 h is unlikely
to help much; more data is.

## Lessons from this run

- **Augmentation from step 0 stalls CTC.** A first attempt with full augmentation from the start sat in the CTC
  "blank plateau" for 5,000 steps (dev WER 190–230 %, CTC 98 %). A 32-utterance overfit test ruled out a bug;
  training on clean audio first fixed it. That is now the default (`--augment-from-step 3000`).
- **GPU synchronisation points matter on Windows.** The training step synchronised with the GPU dozens of
  times (per-utterance SpecAugment, blocking copies, per-step loss reads). Removing them raised throughput from
  ~1,350× to ~1,550× realtime; data loading on 10 CPU workers is now the limit (13 workers oversubscribed the CPU
  and was slower).
- Throughput occasionally halved for an epoch (GPU 30–40 % busy, nothing saturated, not thermal, not memory
  spill, not the data). Restarting from a checkpoint fixed it twice and not the third time; the cause is not known.

## Reproduce

```bash
python -m compass_stt.data.prepare librispeech-hf --split train-clean-100 --out-dir data/ls --out data/ls/train-clean-100.jsonl
python -m compass_stt.data.prepare librispeech-hf --split dev-clean --out-dir data/ls --out data/ls/dev-clean.jsonl
python -m compass_stt.train --train data/ls/train-clean-100.jsonl --dev data/ls/dev-clean.jsonl --out runs/tiny \
    --preset tiny --resume --schedule-hours 5 --max-steps 1000000 --batch-seconds 600 --lr 1e-3 --warmup 1000 \
    --workers 10 --eval-every 1000 --eval-utts 300 --save-every 250 --concat-prob 0.3 --max-item-seconds 25
python -m compass_stt.evaluate --model runs/tiny/best.pt --manifest data/ls/test-clean.jsonl data/ls/test-other.jsonl --beam-size 5
```
