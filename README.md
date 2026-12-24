# Compass STT

A compact, Whisper-style speech-to-text model for English, written from scratch in PyTorch:
model, tokenizer, training, decoding, long-form transcription, evaluation and data tools.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MusharrafAtCygnus/compass-stt/blob/claude/adoring-bell-w8unjm/notebooks/train_colab.ipynb)

## What it is

Same interface and decoding behaviour as Whisper: 16 kHz log-Mel input, `<|startoftranscript|><|en|><|transcribe|>`
prompts, segment timestamps, previous-text conditioning, beam search, temperature fallback, no-speech detection,
30 s sliding-window long-form transcription, txt/srt/vtt/json output.

It is built to be **lighter** than Whisper at the same quality class:

| | Whisper | Compass STT |
|---|---|---|
| Encoder | Transformer | **Conformer-style** (attention + depthwise-conv module): better acoustic modelling per parameter |
| Decoder | as deep as the encoder | **2–4 layers** (deep encoder, shallow decoder): the per-token cost of decoding is several times lower |
| Vocabulary | 51,864 multilingual BPE tokens | **1,024 English BPE pieces** (byte fallback, so any text still encodes) |
| Training objective | cross-entropy | **joint CTC + attention**: faster convergence, fewer hallucinations and loops; CTC also gives a fast decoding mode and rescoring |
| Batching | every input padded to 30 s | **variable-length batches** with masking: much cheaper training and inference on short audio |

| Compass preset | params | Whisper model it is sized against | params |
|---|---|---|---|
| `nano` | 9.4 M | tiny.en | 39 M |
| `tiny` | 27 M | base.en | 74 M |
| `base` | 67 M | small.en | 244 M |
| `small` | 185 M | medium.en | 769 M |

Speed: one CPU thread, 8 s clip, 40 output tokens (`python scripts/benchmark.py --threads 1`). Weights are
random, so this measures compute only. Whisper-shaped models are encoded at 30 s, as Whisper always pads to 30 s.

| model | params | time | real-time factor |
|---|---|---|---|
| Compass `nano` | 9.4 M | 0.11 s | 0.014 |
| Compass `tiny` | 27 M | 0.28 s | 0.035 |
| Whisper tiny.en shape | 37 M | 0.84 s | 0.104 |
| Whisper base.en shape | 72 M | 2.02 s | 0.253 |

## Honest status of the weights

Architecture, code and recipes are complete and tested. **Matching or beating Whisper's English WER depends
on training data and GPU time, not code.** Whisper was trained on 680,000 hours of audio.

**Results** ([full report](docs/RESULTS.md)): `tiny` (27 M) trained on one RTX 3090 on LibriSpeech.
Weights: [huggingface.co/musharrafatcygnus/compass-stt-tiny-en](https://huggingface.co/musharrafatcygnus/compass-stt-tiny-en) (`model.pt`, 108 MB).
Same utterances, normaliser and beam size (5) for every system:

| WER (%) | test-clean | test-other | params | training audio |
|---|---|---|---|---|
| **Compass `tiny`, 960 h (24 h of training)** | **3.94** | **9.76** | 27 M | 961 h |
| Compass `tiny`, 100 h (5 h of training) | 9.15 | 23.34 | 27 M | 100 h |
| Whisper tiny.en | 5.08 | 12.21 | 39 M | ~438,000 h |
| Whisper base.en | 3.95 | 9.36 | 74 M | ~438,000 h |

On full LibriSpeech, Compass `tiny` matches Whisper base.en on test-clean with 2.7× fewer parameters, is 0.4 points
behind it on test-other, and makes ~20 % fewer errors than Whisper tiny.en on both. It decodes ~5.5× faster on the
same GPU (RTF 0.0064 against 0.035 on test-clean). These are in-domain numbers on read speech; Whisper is
evaluated zero-shot and is expected to be stronger on calls, meetings, accents and noise, where Compass has not
been measured.

* `runs/` in this repo's sandbox: a `nano` model trained on **CPU only** (4 cores, no GPU) on ~60 h of
  *synthetic* eSpeak speech plus the Free Spoken Digit Dataset. It works on synthetic and clean
  read-style speech and proves the pipeline end to end. **It is not competitive with Whisper on natural human
  speech**: it has never heard enough real voices.
* To get a real model, run the **Colab notebook** (free T4 GPU). It trains on LibriSpeech (100–960 h)
  and includes a head-to-head cell that scores OpenAI Whisper and Compass with the same normaliser
  on the same utterances. Expect a `tiny` (27 M) model trained on LibriSpeech-460 for a day of T4 time to
  be competitive with Whisper tiny.en/base.en *on LibriSpeech-style read speech*. To beat Whisper on general
  English (accents, noise, phone calls, meetings), train `tiny`/`base` on several thousand hours: add
  Common Voice, People's Speech, GigaSpeech and so on with `compass_stt.data.prepare`.

## Install

```bash
pip install -e .            # torch, torchaudio, numpy, soundfile, sentencepiece
# ffmpeg is used for mp3/m4a/video input
```

## Transcribe

```bash
compass-stt meeting.mp3 --model best.pt -f srt -o out/      # beam search 5, timestamps, fallback
compass-stt clip.wav --model best.pt --without-timestamps --beam-size 1 --quiet
```

```python
import compass_stt
model = compass_stt.load_model("best.pt")
result = compass_stt.transcribe(model, "audio.flac")          # long-form, any length
print(result["text"])
for s in result["segments"]:
    print(f'{s["start"]:.2f}-{s["end"]:.2f} {s["text"]}')

# low-level: one ≤30 s window, Whisper-style options
mel = compass_stt.log_mel_spectrogram("clip.wav")
res = compass_stt.decode(model, mel, compass_stt.DecodingOptions(beam_size=5, without_timestamps=True,
                                                                 ctc_weight=0.3))
```

`ctc_weight > 0` rescores the beam with the CTC head (joint CTC/attention decoding). This is a good guard against
hallucinated or repeated text.

## Train

```bash
# 1. manifests (JSONL: {"audio", "text", "duration"})
python -m compass_stt.data.prepare librispeech --root /data/LibriSpeech --split train-clean-100 --out train.jsonl
python -m compass_stt.data.prepare librispeech --root /data/LibriSpeech --split dev-clean       --out dev.jsonl
python -m compass_stt.data.prepare folder --root my_recordings/ --out mine.jsonl   # x.wav + x.txt pairs
python -m compass_stt.data.prepare commonvoice --root cv-corpus/en --split train --out cv.jsonl

# 2. train (GPU: AMP and on-GPU features are automatic; resumable)
python -m compass_stt.train --train train.jsonl mine.jsonl --dev dev.jsonl --out runs/tiny \
    --preset tiny --max-steps 60000 --batch-seconds 1000 --resume

# 3. evaluate
python -m compass_stt.evaluate --model runs/tiny/best.pt --manifest test-clean.jsonl --beam-size 5
```

Training details: label-smoothed CE + 0.3·CTC, AdamW with warm-up and cosine decay, EMA weights for evaluation
and export, duration-bucketed dynamic batches, and on-the-fly augmentation: speed perturbation, gain,
white/pink/brown/modulated noise, synthetic reverb, telephone band, and SpecAugment. Several utterances are
stitched into one clip with pauses so the model learns segment timestamps. Noise-only clips teach
`<|nospeech|>`, and random previous-text prompts teach `<|startofprev|>` conditioning.

Augmentation starts at `--augment-from-step` (default 3000). The first steps train on clean audio. With
augmentation on from step 0, the `tiny` preset on train-clean-100 never left the CTC "blank plateau": after 4,000
steps the CTC loss was ~5.6 and dev CTC WER 98%. With clean warm-up steps, it left the plateau after ~600 steps.
Pass `--augment-from-step 0` for the old behaviour.

No speech data at hand? `python -m compass_stt.data.synth --text books.txt --out data/synth` builds a
synthetic corpus with eSpeak NG (+ MBROLA) across 8 accents and ~50 voices. Use it only for bootstrapping and testing.

## Serve (production)

An HTTP server with an OpenAI-compatible transcription endpoint (`/v1/audio/transcriptions`), so existing
OpenAI-SDK clients work by changing the base URL.

```bash
pip install -e ".[server]"
COMPASS_MODEL=runs/tiny/best.pt COMPASS_API_KEYS=change-me compass-stt-serve --host 0.0.0.0 --port 8000

curl -H "Authorization: Bearer change-me" -F file=@meeting.mp3 http://localhost:8000/v1/audio/transcriptions
curl -H "Authorization: Bearer change-me" -F file=@meeting.mp3 -F response_format=srt \
     http://localhost:8000/v1/audio/transcriptions
```

| endpoint | purpose |
|---|---|
| `POST /v1/audio/transcriptions` | multipart `file` (any format ffmpeg reads); `response_format` = `json` / `text` / `srt` / `vtt` / `verbose_json`; optional `prompt`, `temperature`, `beam_size`, `timestamps` |
| `GET /healthz` | liveness (process up) |
| `GET /readyz` | readiness: 200 once the model is loaded, 503 before or if loading failed |
| `GET /metrics` | Prometheus: requests by status, latency histogram, audio seconds, inference seconds, queue depth, in-flight |
| `GET /docs` | OpenAPI UI |

Operational behaviour:
- **Auth:** bearer tokens from `COMPASS_API_KEYS`, comma-separated and compared in constant time. Probes and metrics stay open.
- **Limits:** upload size (`COMPASS_MAX_UPLOAD_MB`) and audio length (`COMPASS_MAX_AUDIO_SECONDS`) are rejected with 413. A bounded wait queue (`COMPASS_MAX_QUEUE`) answers 503 when full, so clients can back off. Requests time out with 504 (`COMPASS_REQUEST_TIMEOUT`).
- **Concurrency:** inference runs in a worker thread, so probes and metrics stay responsive during long files. Scale by adding replicas or `--workers N` (one model copy each), not by raising concurrency on one GPU.
- **Safe model loading:** checkpoints are read with `torch.load(weights_only=True)`, so a tampered `.pt` cannot run code when loaded.
- **CPU cost:** `COMPASS_QUANTIZE=int8` (or `compass-stt-eval --quantize int8`) converts the linear layers to dynamic int8 for CPU serving. Measure speed and WER on your own audio first.
- **Observability:** each response carries `x-request-id`, taken from the client if it sends one. Each request logs one JSON line with status, audio seconds, inference seconds and real-time factor. Errors use the OpenAI error shape `{"error": {"message", "type", "request_id"}}`.

Docker (CUDA 12.4 by default; the model is mounted at run time):

```bash
docker build -t compass-stt .
docker run --gpus all -p 8000:8000 -v $PWD/runs/tiny:/models:ro \
    -e COMPASS_MODEL=/models/best.pt -e COMPASS_API_KEYS=change-me compass-stt
# CPU image
docker build -t compass-stt:cpu --build-arg BASE=python:3.12-slim \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
```

CI (`.github/workflows/ci.yml`) runs the test suite on Python 3.10 and 3.12. It also builds the CPU image and checks that the server starts.
## Layout

```
compass_stt/
  audio.py        log-Mel front end (Whisper-compatible), audio loading
  tokenizer.py    SentencePiece BPE + Whisper-style special/timestamp tokens
  model.py        Conformer encoder, Transformer decoder, CTC head, KV cache, presets
  decoding.py     greedy / sampling / beam search, timestamp rules, CTC decode + rescoring
  transcribe.py   long-form transcription + CLI + srt/vtt/json writers
  train.py        trainer
  evaluate.py     WER/CER/RTF evaluation
  server.py       production HTTP server (OpenAI-compatible API, health, metrics, auth, limits)
  normalizers.py  English text normaliser for WER
  data/           dataset + augmentation, manifest builders, synthetic TTS corpus, text cleaning
notebooks/train_colab.ipynb   one-click GPU training on LibriSpeech
tests/                        unit tests (pytest)
```

## License

MIT
