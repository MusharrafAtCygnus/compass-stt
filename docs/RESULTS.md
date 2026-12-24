# Compass STT `tiny`: LibriSpeech results

Two training runs of the `tiny` preset (27 M parameters) on one RTX 3090, each compared with OpenAI Whisper
on the same utterances, with the same text normaliser and the same decoding settings.

| WER (%) | test-clean | test-other | params | training audio |
|---|---|---|---|---|
| **Compass `tiny`, LibriSpeech 960 h** | **3.94** | **9.76** | 27 M | 961 h |
| Compass `tiny`, LibriSpeech 100 h | 9.15 | 23.34 | 27 M | 100 h |
| Whisper tiny.en | 5.08 | 12.21 | 39 M | ~438,000 h |
| Whisper base.en | 3.95 | 9.36 | 74 M | ~438,000 h |

# Run 2: full LibriSpeech (960 h)

## Setup

| | |
|---|---|
| Model | Compass `tiny`, same architecture as run 1, **27 M parameters** |
| Training data | LibriSpeech `train-clean-100` + `train-clean-360` + `train-other-500`: 281,241 utterances, **961 h**, 2,338 speakers |
| Initialisation | warm start from the run-1 checkpoint (`--init`) |
| Hardware | one RTX 3090 (24 GB), Windows 11, i5-14490F, 10 data-loader workers |
| Schedule | 24 h of training (time-based cosine schedule, floor 2e-5), peak LR 1e-3, warm-up 1,000 steps, 600 s of audio per batch, EMA weights |
| Augmentation | on from step 0 (the warm start is past the CTC blank plateau); otherwise as run 1 |
| Steps | 258,053 (~32 epochs), mean throughput ~1,550× realtime |
| Checkpoint | `best.pt`: EMA weights at step 256,000 (best dev WER, 300 dev-clean utterances, greedy) |

## Test results

Same protocol as run 1: beam size 5, no language model, `EnglishTextNormalizer` for every system, the same
2,611 test-clean and 2,932 test-other utterances (clips over 30 s excluded). The Whisper numbers are the
run-1 Whisper transcripts re-scored, not a new Whisper run.

| WER (%) | test-clean | test-other | CER test-clean | CER test-other |
|---|---|---|---|---|
| **Compass `tiny` (960 h)** | **3.94** | **9.76** | 1.66 | 4.95 |
| Whisper tiny.en | 5.08 | 12.21 | 2.02 | 6.22 |
| Whisper base.en | 3.95 | 9.36 | 1.58 | 4.72 |

- **Against Whisper base.en:** level on test-clean (3.94 against 3.95) with 2.7× fewer parameters; 0.4 points
  behind on test-other, the noisier and more accented half.
- **Against Whisper tiny.en:** 22 % fewer word errors on test-clean and 20 % fewer on test-other.
- **Against run 1 (100 h):** 57 % fewer errors on test-clean and 58 % fewer on test-other. Ten times the data
  closed the gap, as run 1 predicted; no code change to the model was needed.

This is in-domain: LibriSpeech is read audiobook speech, which is what Compass was trained on, while Whisper is a
general-purpose model evaluated zero-shot. On phone calls, meetings, strong accents or noisy far-field audio Whisper
is expected to be stronger; Compass has not been measured there. The scores ignore casing and punctuation.

Speed, same GPU, beam size 5, batches of 16 (real-time factor, lower is faster):

| RTF | test-clean | test-other |
|---|---|---|
| **Compass `tiny` (960 h)** | **0.0064** | **0.0218** |
| Whisper tiny.en | 0.0352 | 0.0378 |
| Whisper base.en | 0.0350 | 0.0368 |

## Training curve

Dev WER (300 dev-clean utterances, greedy, EMA weights; CTC-only decoding in brackets):

| step | 2k | 20k | 40k | 60k | 80k | 100k | 120k | 140k | 160k | 180k | 200k | 220k | 240k | 256k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WER % | 11.2 | 8.1 | 6.6 | 6.2 | 5.8 | 5.2 | 4.9 | 4.3 | 4.4 | 4.3 | 3.9 | 3.7 | 3.5 | **3.33** |
| (CTC %) | 14.7 | 11.9 | 10.4 | 9.4 | 8.6 | 8.4 | 8.0 | 7.0 | 6.8 | 6.3 | 6.1 | 5.8 | 5.4 | 5.3 |

Unlike run 1, dev WER kept falling until the end; most of the gain came in the second half of the cosine schedule,
as the learning rate decayed. The greedy attention WER was noisier than CTC WER from check to check (single long
utterances with a repeated or dropped phrase); beam search on the test sets does not show this.

## Lessons from this run

- **Hybrid CPUs (P-cores + E-cores) on Windows halve throughput** when the GPU-feeding process is moved to
  efficiency cores or put in EcoQoS while in the background: each step's launch and sync work then runs on a slow
  core while the GPU idles. `compass_stt.train` now disables power throttling for itself and its loader workers and
  raises its own priority (`--priority`, default `high`); this removed the half-speed phases seen in run 1.
- **Checkpoint writes and epoch boundaries stalled the GPU.** Checkpoints are now written by a background thread
  from a CPU snapshot, and the next epoch's loader workers start 300 batches before the current epoch ends.
- **Data loading is the limit.** 10 workers on this 6P + 4E CPU keep the GPU ~80 % busy; a one-off ~30 s pause about
  once an hour remains unexplained (under 1 % of time).
- **Resume survives power cuts.** The run was restarted from `last.pt` several times, including by a startup task
  after a reboot, with no loss beyond the restarted epoch's ordering.

## Reproduce

```bash
python -m compass_stt.data.prepare librispeech-hf --split train-clean-360 --out-dir data/ls --out data/ls/train-clean-360.jsonl
python -m compass_stt.data.prepare librispeech-hf --split train-other-500 --out-dir data/ls --out data/ls/train-other-500.jsonl
python -m compass_stt.train --train data/ls/train-clean-100.jsonl data/ls/train-clean-360.jsonl data/ls/train-other-500.jsonl \
    --dev data/ls/dev-clean.jsonl --out runs/tiny960 --preset tiny --init runs/tiny/best.pt --resume \
    --schedule-hours 24 --max-steps 1000000 --batch-seconds 600 --max-item-seconds 25 --lr 1e-3 --warmup 1000 \
    --augment-from-step 0 --concat-prob 0.3 --workers 10 --eval-every 2000 --eval-utts 300 --save-every 500
python -m compass_stt.evaluate --model runs/tiny960/best.pt --manifest data/ls/test-clean.jsonl data/ls/test-other.jsonl --beam-size 5
```

# Run 1: LibriSpeech train-clean-100 (100 h)

First real (non-synthetic) training run of the `tiny` preset.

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
