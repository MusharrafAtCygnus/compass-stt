"""Long-form transcription (any length audio) and the ``compass-stt`` command line tool.

The audio is processed in 30 s windows. Each window is decoded with segment
timestamps; the window then advances to the end of the last *complete* segment
(Whisper's "seek" strategy), so words are not cut at window borders. Decoding
falls back to higher temperatures when the output looks degenerate (too
repetitive or too unlikely), and windows that the model believes contain no
speech are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .audio import (FRAMES_PER_SECOND, HOP_LENGTH, N_FRAMES, N_SAMPLES, SAMPLE_RATE, TIME_PRECISION, load_audio,
                    log_mel_spectrogram)
from .decoding import DecodingOptions, DecodingResult, decode


def _decode_with_fallback(model, mel: torch.Tensor, opts: DecodingOptions, temperatures: Sequence[float],
                          compression_ratio_threshold: Optional[float], logprob_threshold: Optional[float],
                          no_speech_threshold: Optional[float]) -> DecodingResult:
    result = None
    for t in temperatures:
        kw = {"temperature": t}
        if t > 0:
            kw.update(beam_size=None, patience=None, best_of=opts.best_of or 5)
        else:
            kw.update(best_of=None)
        result = decode(model, mel, replace(opts, **kw))
        needs_fallback = False
        if compression_ratio_threshold is not None and result.compression_ratio > compression_ratio_threshold:
            needs_fallback = True
        if logprob_threshold is not None and result.avg_logprob < logprob_threshold:
            needs_fallback = True
        if no_speech_threshold is not None and result.no_speech_prob > no_speech_threshold:
            needs_fallback = False  # silence: a low logprob is expected
        if not needs_fallback:
            break
    return result


def transcribe(
    model,
    audio: Union[str, np.ndarray, torch.Tensor],
    *,
    verbose: Optional[bool] = None,
    temperature: Union[float, Tuple[float, ...]] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold: Optional[float] = 2.4,
    logprob_threshold: Optional[float] = -1.0,
    no_speech_threshold: Optional[float] = 0.6,
    condition_on_previous_text: bool = True,
    initial_prompt: Optional[str] = None,
    beam_size: Optional[int] = 5,
    best_of: Optional[int] = 5,
    length_penalty: Optional[float] = None,
    ctc_weight: float = 0.0,
    drop_logprob_threshold: Optional[float] = None,
    language: Optional[str] = "en",
    without_timestamps: bool = False,
    fp16: bool = False,
    chunking: str = "auto",
) -> dict:
    """Transcribe an audio file or waveform of any length.

    ``chunking``: ``"vad"`` cuts the audio at pauses into utterances of at most 25 s and
    decodes each one whole (robust on long recordings: no audio is skipped); ``"window"``
    is the Whisper-style sliding 30 s window driven by predicted timestamps; ``"auto"``
    (default) uses ``"vad"`` for audio longer than 30 s and ``"window"`` otherwise.

    Returns ``{"text", "segments": [{"id", "start", "end", "text", ...}], "language"}``.
    """
    tokenizer = model.tokenizer
    if isinstance(audio, str):
        audio = load_audio(audio)
    if chunking not in ("auto", "vad", "window"):
        raise ValueError(f"chunking must be 'auto', 'vad' or 'window', not {chunking!r}")
    n_samples = audio.shape[-1]
    if chunking == "vad" or (chunking == "auto" and n_samples > N_SAMPLES):
        result = _transcribe_vad(model, audio, temperature=temperature, beam_size=beam_size,
                                 initial_prompt=initial_prompt, no_speech_threshold=no_speech_threshold,
                                 logprob_threshold=logprob_threshold,
                                 compression_ratio_threshold=compression_ratio_threshold, verbose=verbose,
                                 ctc_weight=ctc_weight, min_avg_logprob=drop_logprob_threshold)
        if result["segments"] or chunking == "vad":
            return result
        # no speech found by the VAD (e.g. a very quiet recording): fall back to the window decoder
    mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)  # (n_mels, T)
    total_frames = mel.shape[-1]
    temps = (temperature,) if isinstance(temperature, (int, float)) else tuple(temperature)

    if language is None:
        from .decoding import detect_language

        seg = mel[:, :N_FRAMES]
        langs, _ = detect_language(model, seg)
        language = langs[0]
        if verbose:
            print(f"Detected language: {language}")

    base = DecodingOptions(language=language, beam_size=beam_size, best_of=best_of, length_penalty=length_penalty,
                           ctc_weight=ctc_weight, without_timestamps=without_timestamps, fp16=fp16)
    tb = tokenizer.timestamp_begin
    seek = 0
    all_tokens: List[int] = []
    segments: List[dict] = []
    prompt_reset_since = 0
    if initial_prompt:
        all_tokens.extend(tokenizer.encode(" " + initial_prompt.strip()))

    while seek < total_frames:
        seg_frames = min(N_FRAMES, total_frames - seek)
        if seg_frames < FRAMES_PER_SECOND * 0.1:  # less than 100 ms left
            break
        mel_seg = mel[:, seek : seek + seg_frames]
        if mel_seg.shape[-1] % 2:
            mel_seg = torch.nn.functional.pad(mel_seg, (0, 1))
        offset = seek / FRAMES_PER_SECOND
        seg_duration = seg_frames / FRAMES_PER_SECOND
        prompt = all_tokens[prompt_reset_since:] if condition_on_previous_text else []
        opts = replace(base, prompt=prompt[-200:] if prompt else None)
        result = _decode_with_fallback(model, mel_seg, opts, temps, compression_ratio_threshold, logprob_threshold,
                                       no_speech_threshold)
        tokens = result.tokens

        if no_speech_threshold is not None and result.no_speech_prob > no_speech_threshold:
            if logprob_threshold is None or result.avg_logprob < logprob_threshold:
                seek += seg_frames
                continue

        new_segments: List[dict] = []

        def add(start: float, end: float, toks: List[int]):
            text = tokenizer.decode([t for t in toks if t < tokenizer.eot]).strip()
            if not text:
                return
            new_segments.append({
                "id": len(segments) + len(new_segments), "seek": seek, "start": round(start, 3),
                "end": round(end, 3), "text": text, "tokens": toks, "temperature": result.temperature,
                "avg_logprob": result.avg_logprob, "compression_ratio": result.compression_ratio,
                "no_speech_prob": result.no_speech_prob,
            })

        is_ts = [t >= tb for t in tokens]
        consecutive = [i for i in range(1, len(tokens)) if is_ts[i] and is_ts[i - 1]]
        single_ending = len(tokens) >= 2 and is_ts[-1] and not is_ts[-2]
        if without_timestamps or not any(is_ts):
            add(offset, offset + seg_duration, tokens)
            seek += seg_frames
        elif consecutive:
            slices = list(consecutive)
            if single_ending:
                slices.append(len(tokens))
            last = 0
            for cur in slices:
                piece = tokens[last:cur]
                stamps = [t for t in piece if t >= tb]
                if len(stamps) >= 2 or (len(stamps) == 1 and cur == len(tokens)):
                    start = offset + (stamps[0] - tb) * TIME_PRECISION
                    end = offset + (stamps[-1] - tb) * TIME_PRECISION
                    add(start, max(end, start), piece)
                last = cur
            if single_ending:
                seek += seg_frames
            else:
                # resume from the last complete timestamp
                last_ts = tokens[last - 1] - tb if last > 0 and tokens[last - 1] >= tb else None
                if last_ts is None or last_ts == 0:
                    seek += seg_frames
                else:
                    seek += int(last_ts * TIME_PRECISION * FRAMES_PER_SECOND)
        else:
            stamps = [t for t in tokens if t >= tb]
            duration = seg_duration
            if stamps and stamps[-1] != tb:
                duration = (stamps[-1] - tb) * TIME_PRECISION
            start = offset + ((stamps[0] - tb) * TIME_PRECISION if stamps else 0.0)
            add(start, offset + duration, tokens)
            seek += seg_frames

        if verbose:
            for s in new_segments:
                print(f"[{format_timestamp(s['start'])} --> {format_timestamp(s['end'])}] {s['text']}")
        segments.extend(new_segments)
        all_tokens.extend([t for s in new_segments for t in s["tokens"] if t < tokenizer.eot])
        if not condition_on_previous_text or result.temperature > 0.5:
            prompt_reset_since = len(all_tokens)

    text = " ".join(s["text"] for s in segments).strip()
    return {"text": text, "segments": segments, "language": language}


def _transcribe_vad(model, audio, *, temperature, beam_size, initial_prompt, no_speech_threshold, logprob_threshold,
                    compression_ratio_threshold, verbose, ctc_weight=0.0, min_avg_logprob=None) -> dict:
    from .streaming import StreamingTranscriber

    x = audio.detach().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
    x = x.astype(np.float32, copy=False)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if 0 < peak < 0.5:  # quiet recordings: bring speech above the VAD's absolute floor
        x = x * (0.9 / peak)
    temps = (temperature,) if isinstance(temperature, (int, float)) else tuple(temperature)
    st = StreamingTranscriber(model, partials=False, endpoint_ms=400, max_utterance_s=25.0, beam_size=beam_size or 1,
                              temperatures=temps, prompt=initial_prompt,
                              no_speech_threshold=no_speech_threshold if no_speech_threshold is not None else 1.1,
                              logprob_threshold=logprob_threshold if logprob_threshold is not None else -1e9,
                              compression_ratio_threshold=compression_ratio_threshold or 1e9,
                              ctc_weight=ctc_weight, min_avg_logprob=min_avg_logprob)
    segments = []
    for e in st.feed(x) + st.flush():
        if e["type"] != "final":
            continue
        seg = {"id": len(segments), "start": e["start"], "end": e["end"], "text": e["text"],
               "avg_logprob": e.get("avg_logprob"), "no_speech_prob": e.get("no_speech_prob"),
               "temperature": e.get("temperature")}
        segments.append(seg)
        if verbose:
            print(f"[{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}] {seg['text']}")
    return {"text": " ".join(s["text"] for s in segments).strip(), "segments": segments, "language": "en"}


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float, always_include_hours: bool = False, decimal_marker: str = ".") -> str:
    ms = int(round(seconds * 1000.0))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    hours = f"{h:02d}:" if always_include_hours or h > 0 else ""
    return f"{hours}{m:02d}:{s:02d}{decimal_marker}{ms:03d}"


def write_txt(result: dict, f) -> None:
    for s in result["segments"]:
        print(s["text"].strip(), file=f)


def write_srt(result: dict, f) -> None:
    for i, s in enumerate(result["segments"], 1):
        print(f"{i}\n{format_timestamp(s['start'], True, ',')} --> {format_timestamp(s['end'], True, ',')}\n"
              f"{s['text'].strip()}\n", file=f)


def write_vtt(result: dict, f) -> None:
    print("WEBVTT\n", file=f)
    for s in result["segments"]:
        print(f"{format_timestamp(s['start'])} --> {format_timestamp(s['end'])}\n{s['text'].strip()}\n", file=f)


def write_json(result: dict, f) -> None:
    clean = dict(result)
    clean["segments"] = [{k: v for k, v in s.items() if k != "tokens"} for s in result["segments"]]
    json.dump(clean, f, ensure_ascii=False, indent=2)


WRITERS = {"txt": write_txt, "srt": write_srt, "vtt": write_vtt, "json": write_json}


def cli(argv=None):
    from . import load_model

    p = argparse.ArgumentParser(description="Transcribe audio files with a Compass STT model")
    p.add_argument("audio", nargs="+", help="audio files (anything ffmpeg can read)")
    p.add_argument("--model", required=True, help="path to a .pt checkpoint")
    p.add_argument("--device", default=None)
    p.add_argument("--output-dir", "-o", default=".")
    p.add_argument("--output-format", "-f", default="all", choices=["all"] + sorted(WRITERS))
    p.add_argument("--language", default="en", help="language code, or 'auto' to detect")
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--best-of", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--temperature-increment-on-fallback", type=float, default=0.2)
    p.add_argument("--ctc-weight", type=float, default=0.0, help="joint CTC rescoring weight (0..1)")
    p.add_argument("--lm", default=None, help="language model (.pt from compass_stt.lm) for shallow fusion")
    p.add_argument("--lm-weight", type=float, default=None, help="fusion weight (default: the tuned value)")
    p.add_argument("--lm-bonus", type=float, default=None, help="per-token bonus with fusion (default: tuned)")
    p.add_argument("--initial-prompt", default=None)
    p.add_argument("--no-condition-on-previous-text", action="store_true")
    p.add_argument("--without-timestamps", action="store_true")
    p.add_argument("--chunking", default="auto", choices=["auto", "vad", "window"],
                   help="long audio: cut at pauses (vad) or slide 30 s windows (window); auto = vad above 30 s")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    model = load_model(args.model, args.device)
    if args.lm:
        from .lm import DEFAULT_LM_BONUS, DEFAULT_LM_WEIGHT, attach_lm
        attach_lm(model, args.lm, DEFAULT_LM_WEIGHT if args.lm_weight is None else args.lm_weight,
                  DEFAULT_LM_BONUS if args.lm_bonus is None else args.lm_bonus)
    if args.temperature_increment_on_fallback:
        temps = tuple(np.arange(args.temperature, 1.0 + 1e-6, args.temperature_increment_on_fallback))
    else:
        temps = (args.temperature,)
    os.makedirs(args.output_dir, exist_ok=True)
    for path in args.audio:
        t0 = time.time()
        result = transcribe(model, path, verbose=not args.quiet, temperature=temps, beam_size=args.beam_size,
                            best_of=args.best_of, ctc_weight=args.ctc_weight,
                            language=None if args.language == "auto" else args.language,
                            initial_prompt=args.initial_prompt,
                            condition_on_previous_text=not args.no_condition_on_previous_text,
                            without_timestamps=args.without_timestamps, chunking=args.chunking)
        base = os.path.join(args.output_dir, os.path.splitext(os.path.basename(path))[0])
        formats = sorted(WRITERS) if args.output_format == "all" else [args.output_format]
        for fmt in formats:
            with open(f"{base}.{fmt}", "w", encoding="utf-8") as f:
                WRITERS[fmt](result, f)
        if not args.quiet:
            print(f"# {path}: {time.time() - t0:.1f}s -> {base}.{{{','.join(formats)}}}", file=sys.stderr)
        else:
            print(result["text"])


if __name__ == "__main__":
    cli()
