"""Real-time transcription for voice agents and live calls.

:class:`StreamingTranscriber` takes audio as it arrives (any chunk size, 8 or 16 kHz,
PCM16 / G.711 mu-law / A-law / float32), finds speech with an adaptive energy VAD and
emits events::

    {"type": "speech_start", "start": 3.42}
    {"type": "partial", "text": "I would like to", "start": 3.42}         # while talking
    {"type": "final", "text": "I would like to check my balance.",          # after the pause
     "start": 3.42, "end": 5.86, "avg_logprob": -0.21, "no_speech_prob": 0.01, "latency_ms": 38}

Each utterance is decoded as a whole once the talker pauses (``endpoint_ms`` of
silence), so finals carry the model's full accuracy; partials are cheap greedy decodes
of the audio so far, refreshed every ``partial_interval_ms``. Utterances longer than
``max_utterance_s`` are cut at the quietest recent frame so latency stays bounded.

Times are seconds since the start of the stream. The class is not thread-safe: use
one per call.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from .audio import SAMPLE_RATE, _resample_np, log_mel_spectrogram
from .decoding import DecodingOptions, decode
from .telephony import decode_bytes


@dataclass
class StreamingConfig:
    sample_rate: int = 16000
    encoding: str = "pcm_s16le"
    frame_ms: int = 20
    # VAD
    vad_threshold_db: float = 10.0  # speech = this far above the tracked noise floor ...
    vad_min_dbfs: float = -50.0  # ... and above this absolute level
    speech_start_ms: int = 60  # voiced time needed to open an utterance
    endpoint_ms: int = 600  # trailing silence that closes it
    pre_roll_ms: int = 300  # audio kept from before the detected start
    min_utterance_ms: int = 250  # shorter bursts are dropped as noise
    max_utterance_s: float = 20.0
    # decoding
    partials: bool = True
    partial_interval_ms: int = 700
    beam_size: int = 5
    temperatures: tuple = (0.0, 0.2, 0.4, 0.6)
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    ctc_weight: float = 0.0  # CTC rescoring of the beam (0.3 is the tuned value for file transcription)
    # drop final utterances whose average log-prob (speech model alone) stays below this after the
    # temperature fallback: speech in another language or noise the model can only guess at
    min_avg_logprob: Optional[float] = None
    prompt: Optional[str] = None  # domain words / names, e.g. "Cygnus Pay, IBAN, OTP"
    condition_on_previous: bool = False


class EnergyVAD:
    """Frame-level speech detector with an adaptive noise floor (no extra model)."""

    def __init__(self, threshold_db: float = 10.0, min_dbfs: float = -50.0):
        self.threshold_db = threshold_db
        self.min_dbfs = min_dbfs
        self.floor: Optional[float] = None

    def __call__(self, frame: np.ndarray) -> bool:
        db = 10.0 * math.log10(float(np.mean(frame.astype(np.float64) ** 2)) + 1e-12)
        if self.floor is None:
            self.floor = min(max(db, -75.0), -35.0)
        speech = db > max(self.floor + self.threshold_db, self.min_dbfs)
        if db < self.floor:
            self.floor = 0.7 * self.floor + 0.3 * db  # falls fast
        elif not speech:
            self.floor = 0.995 * self.floor + 0.005 * db  # rises slowly with steady noise
        else:
            self.floor += 0.0005  # never latch onto loud speech as "noise"
        return speech


class StreamingTranscriber:
    def __init__(self, model, config: Optional[StreamingConfig] = None, **overrides):
        cfg = config or StreamingConfig()
        if overrides:
            cfg = replace(cfg, **overrides)
        if cfg.sample_rate not in (8000, 16000, 22050, 24000, 32000, 44100, 48000):
            raise ValueError(f"unsupported sample_rate {cfg.sample_rate}")
        decode_bytes(b"", cfg.encoding)  # validates the encoding
        self.cfg = cfg
        self.model = model
        self.sr = cfg.sample_rate
        self.frame = max(1, self.sr * cfg.frame_ms // 1000)
        self.vad = EnergyVAD(cfg.vad_threshold_db, cfg.vad_min_dbfs)
        self.fp16 = str(getattr(model, "device", "cpu")).startswith("cuda")
        self._pending = np.zeros(0, np.float32)  # input not yet a whole frame
        self._history: Deque[np.ndarray] = deque(maxlen=max(1, cfg.pre_roll_ms // cfg.frame_ms))
        self._utt: List[np.ndarray] = []
        self._utt_energy: List[float] = []
        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0
        self._frames_seen = 0
        self._utt_start_frame = 0
        self._last_partial_frames = 0
        self._last_partial_text = ""
        self._previous_text = ""
        self.stats: Dict[str, float] = {"audio_s": 0.0, "decode_s": 0.0, "finals": 0, "partials": 0}

    # ------------------------------------------------------------------ input
    def feed(self, data) -> List[dict]:
        """Add audio (bytes in the configured encoding, or a float32 numpy array at the
        configured sample rate); returns any events it produced."""
        x = decode_bytes(data, self.cfg.encoding) if isinstance(data, (bytes, bytearray, memoryview)) \
            else np.asarray(data, dtype=np.float32)
        if x.size == 0:
            return []
        self.stats["audio_s"] += len(x) / self.sr
        buf = np.concatenate([self._pending, x]) if self._pending.size else x
        n = len(buf) // self.frame
        self._pending = buf[n * self.frame:].copy()
        events: List[dict] = []
        for k in range(n):
            events += self._on_frame(buf[k * self.frame:(k + 1) * self.frame])
        return events

    def flush(self) -> List[dict]:
        """End of stream: finalise whatever is being spoken."""
        events: List[dict] = []
        if self._pending.size:
            pad = np.zeros(self.frame - self._pending.size, np.float32)
            events += self._on_frame(np.concatenate([self._pending, pad]))
            self._pending = np.zeros(0, np.float32)
        if self._in_speech:
            events += self._finalize(len(self._utt))
        return events

    # ------------------------------------------------------------------ VAD state machine
    def _t(self, frames: int) -> float:
        return round(frames * self.frame / self.sr, 3)

    def _on_frame(self, f: np.ndarray) -> List[dict]:
        cfg = self.cfg
        voiced = self.vad(f)
        idx = self._frames_seen
        self._frames_seen += 1
        events: List[dict] = []
        if not self._in_speech:
            self._history.append(f)
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run * cfg.frame_ms >= cfg.speech_start_ms:
                self._in_speech = True
                self._utt = list(self._history)
                self._utt_energy = [float(np.mean(h ** 2)) for h in self._utt]
                self._utt_start_frame = idx + 1 - len(self._utt)
                self._history.clear()
                self._silence_run = 0
                self._last_partial_frames = 0
                self._last_partial_text = ""
                events.append({"type": "speech_start", "start": self._t(self._utt_start_frame)})
            return events

        self._utt.append(f)
        self._utt_energy.append(float(np.mean(f ** 2)))
        self._silence_run = 0 if voiced else self._silence_run + 1
        n = len(self._utt)
        if self._silence_run * cfg.frame_ms >= cfg.endpoint_ms:
            keep = n - self._silence_run + max(1, 200 // cfg.frame_ms)  # keep 200 ms of the pause
            return events + self._finalize(min(n, keep))
        if n * cfg.frame_ms >= cfg.max_utterance_s * 1000:
            # cut at the quietest frame of the last 3 s so no word is split
            look = min(n - 1, 3000 // cfg.frame_ms)
            tail = np.asarray(self._utt_energy[n - look:])
            cut = n - look + int(np.argmin(tail)) + 1
            return events + self._finalize(cut, continue_speech=True)
        if cfg.partials and (n - self._last_partial_frames) * cfg.frame_ms >= cfg.partial_interval_ms:
            self._last_partial_frames = n
            text = self._decode(np.concatenate(self._utt), partial=True)
            if text and text != self._last_partial_text:
                self._last_partial_text = text
                self.stats["partials"] += 1
                events.append({"type": "partial", "text": text, "start": self._t(self._utt_start_frame)})
        return events

    def _finalize(self, n_frames: int, continue_speech: bool = False) -> List[dict]:
        cfg = self.cfg
        frames, rest = self._utt[:n_frames], self._utt[n_frames:]
        start = self._utt_start_frame
        end = start + n_frames
        events: List[dict] = []
        if frames and len(frames) * cfg.frame_ms >= cfg.min_utterance_ms:
            t0 = time.perf_counter()
            res = self._decode(np.concatenate(frames), partial=False)
            if res is not None:
                text, info = res
                if text:
                    self.stats["finals"] += 1
                    if cfg.condition_on_previous:
                        self._previous_text = (self._previous_text + " " + text)[-400:]
                    events.append({"type": "final", "text": text, "start": self._t(start), "end": self._t(end),
                                   "latency_ms": int((time.perf_counter() - t0) * 1000), **info})
        if continue_speech:
            self._utt = rest
            self._utt_energy = self._utt_energy[n_frames:]
            self._utt_start_frame = end
            self._last_partial_frames = 0
            self._last_partial_text = ""
        else:
            self._in_speech = False
            self._utt, self._utt_energy = [], []
            self._voiced_run = 0
            self._history.clear()
        self._silence_run = 0
        return events

    # ------------------------------------------------------------------ model
    def _decode(self, audio: np.ndarray, partial: bool):
        cfg = self.cfg
        t0 = time.perf_counter()
        if self.sr != SAMPLE_RATE:
            audio = _resample_np(audio, self.sr, SAMPLE_RATE)
        mel = log_mel_spectrogram(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
                                  n_mels=self.model.dims.n_mels)
        if mel.shape[-1] % 2:
            mel = torch.nn.functional.pad(mel, (0, 1))
        prompt_text = " ".join(p for p in (cfg.prompt, self._previous_text if cfg.condition_on_previous else "")
                               if p).strip()
        prompt = self.model.tokenizer.encode(" " + prompt_text)[-200:] if prompt_text else None
        base = DecodingOptions(language="en", without_timestamps=True, fp16=self.fp16, prompt=prompt,
                               ctc_weight=cfg.ctc_weight)
        with torch.inference_mode():
            if partial:
                r = decode(self.model, mel, replace(base, beam_size=None))
                self.stats["decode_s"] += time.perf_counter() - t0
                if r.no_speech_prob > cfg.no_speech_threshold:
                    return ""
                return r.text.strip()
            from .transcribe import _decode_with_fallback

            r = _decode_with_fallback(self.model, mel, replace(base, beam_size=cfg.beam_size), cfg.temperatures,
                                      cfg.compression_ratio_threshold, cfg.logprob_threshold, cfg.no_speech_threshold)
        self.stats["decode_s"] += time.perf_counter() - t0
        if r.no_speech_prob > cfg.no_speech_threshold and r.avg_logprob < cfg.logprob_threshold:
            return "", {}
        if r.compression_ratio > cfg.compression_ratio_threshold:  # repetition loop even after fallback
            return "", {}
        if cfg.min_avg_logprob is not None and r.avg_logprob < cfg.min_avg_logprob:
            return "", {}
        return r.text.strip(), {"avg_logprob": round(float(r.avg_logprob), 4),
                                "no_speech_prob": round(float(r.no_speech_prob), 4),
                                "temperature": r.temperature}
