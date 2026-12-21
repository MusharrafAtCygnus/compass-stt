"""Tokenizer: a SentencePiece BPE text vocabulary plus Whisper-style special tokens.

Token id layout (``n_text`` = size of the SentencePiece model)::

    [0, n_text)                text pieces (byte-fallback BPE, so any UTF-8 text is encodable)
    n_text + 0                 <|endoftext|>
    n_text + 1                 <|startoftranscript|>
    n_text + 2 ...             one <|xx|> token per language
    ...                        <|translate|> <|transcribe|> <|startoflm|> <|startofprev|>
                               <|nospeech|> <|notimestamps|>
    timestamp_begin + k        <|k*0.02|> for k = 0 .. 1500   (0.00 s .. 30.00 s)

A decoding prompt looks like::

    [<|startofprev|> previous text...] <|startoftranscript|> <|en|> <|transcribe|> [<|notimestamps|>]

and the target is either plain text or ``<|t0|> text <|t1|><|t2|> text <|t3|>`` followed
by ``<|endoftext|>``.
"""

from __future__ import annotations

import io
import os
import string
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LANGUAGES: Dict[str, str] = {
    "en": "english", "zh": "chinese", "de": "german", "es": "spanish", "ru": "russian",
    "ko": "korean", "fr": "french", "ja": "japanese", "pt": "portuguese", "tr": "turkish",
    "pl": "polish", "ca": "catalan", "nl": "dutch", "ar": "arabic", "sv": "swedish",
    "it": "italian", "id": "indonesian", "hi": "hindi", "fi": "finnish", "vi": "vietnamese",
    "he": "hebrew", "uk": "ukrainian", "el": "greek", "ms": "malay", "cs": "czech",
    "ro": "romanian", "da": "danish", "hu": "hungarian", "ta": "tamil", "no": "norwegian",
    "th": "thai", "ur": "urdu", "hr": "croatian", "bg": "bulgarian", "lt": "lithuanian",
    "la": "latin", "mi": "maori", "ml": "malayalam", "cy": "welsh", "sk": "slovak",
    "te": "telugu", "fa": "persian", "lv": "latvian", "bn": "bengali", "sr": "serbian",
    "az": "azerbaijani", "sl": "slovenian", "kn": "kannada", "et": "estonian", "mk": "macedonian",
    "br": "breton", "eu": "basque", "is": "icelandic", "hy": "armenian", "ne": "nepali",
    "mn": "mongolian", "bs": "bosnian", "kk": "kazakh", "sq": "albanian", "sw": "swahili",
    "gl": "galician", "mr": "marathi", "pa": "punjabi", "si": "sinhala", "km": "khmer",
    "sn": "shona", "yo": "yoruba", "so": "somali", "af": "afrikaans", "oc": "occitan",
    "ka": "georgian", "be": "belarusian", "tg": "tajik", "sd": "sindhi", "gu": "gujarati",
    "am": "amharic", "yi": "yiddish", "lo": "lao", "uz": "uzbek", "fo": "faroese",
    "ht": "haitian creole", "ps": "pashto", "tk": "turkmen", "nn": "nynorsk", "mt": "maltese",
    "sa": "sanskrit", "lb": "luxembourgish", "my": "myanmar", "bo": "tibetan", "tl": "tagalog",
    "mg": "malagasy", "as": "assamese", "tt": "tatar", "haw": "hawaiian", "ln": "lingala",
    "ha": "hausa", "ba": "bashkir", "jw": "javanese", "su": "sundanese", "yue": "cantonese",
}
TO_LANGUAGE_CODE = {name: code for code, name in LANGUAGES.items()}

N_TIMESTAMPS = 1501  # 0.00 .. 30.00 in 0.02 s steps


def train_sentencepiece(
    texts: Iterable[str],
    output_prefix: str,
    vocab_size: int = 1000,
    model_type: str = "bpe",
    character_coverage: float = 1.0,
) -> str:
    """Train a byte-fallback SentencePiece model on ``texts`` and return its path."""
    import sentencepiece as spm

    os.makedirs(os.path.dirname(os.path.abspath(output_prefix)), exist_ok=True)
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(list(texts)),
        model_prefix=output_prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        byte_fallback=True,
        split_digits=True,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        normalization_rule_name="identity",
        remove_extra_whitespaces=True,
        num_threads=os.cpu_count() or 1,
        train_extremely_large_corpus=False,
        minloglevel=2,
    )
    return output_prefix + ".model"


@dataclass
class Tokenizer:
    """Text tokenizer with Whisper-compatible special-token semantics."""

    sp_model_proto: bytes
    languages: Tuple[str, ...] = tuple(LANGUAGES.keys())
    language: Optional[str] = None
    task: Optional[str] = None
    special_tokens: Dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor()
        self.sp.LoadFromSerializedProto(self.sp_model_proto)
        n = self.sp.GetPieceSize()
        names = ["<|endoftext|>", "<|startoftranscript|>"]
        names += [f"<|{lang}|>" for lang in self.languages]
        names += ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
                  "<|nospeech|>", "<|notimestamps|>"]
        self.special_tokens = {name: n + i for i, name in enumerate(names)}
        self._id_to_special = {v: k for k, v in self.special_tokens.items()}

    # -- construction -------------------------------------------------------
    @classmethod
    def from_file(cls, path: str, **kwargs) -> "Tokenizer":
        with open(path, "rb") as f:
            return cls(f.read(), **kwargs)

    def with_options(self, language: Optional[str] = None, task: Optional[str] = None) -> "Tokenizer":
        tok = Tokenizer.__new__(Tokenizer)
        tok.__dict__.update(self.__dict__)
        # cached properties depending on language/task must not be shared
        for key in ("sot_sequence", "sot_sequence_including_notimestamps", "language_token"):
            tok.__dict__.pop(key, None)
        tok.language = language
        tok.task = task
        return tok

    # -- sizes --------------------------------------------------------------
    @property
    def n_text_tokens(self) -> int:
        return self.sp.GetPieceSize()

    @property
    def timestamp_begin(self) -> int:
        return self.special_tokens["<|notimestamps|>"] + 1

    @property
    def n_vocab(self) -> int:
        return self.timestamp_begin + N_TIMESTAMPS

    # -- special ids --------------------------------------------------------
    @property
    def eot(self) -> int:
        return self.special_tokens["<|endoftext|>"]

    @property
    def sot(self) -> int:
        return self.special_tokens["<|startoftranscript|>"]

    @property
    def transcribe(self) -> int:
        return self.special_tokens["<|transcribe|>"]

    @property
    def translate(self) -> int:
        return self.special_tokens["<|translate|>"]

    @property
    def sot_lm(self) -> int:
        return self.special_tokens["<|startoflm|>"]

    @property
    def sot_prev(self) -> int:
        return self.special_tokens["<|startofprev|>"]

    @property
    def no_speech(self) -> int:
        return self.special_tokens["<|nospeech|>"]

    @property
    def no_timestamps(self) -> int:
        return self.special_tokens["<|notimestamps|>"]

    @property
    def unk(self) -> int:
        return self.sp.unk_id()

    def to_language_token(self, language: str) -> int:
        token = self.special_tokens.get(f"<|{language}|>")
        if token is None:
            raise KeyError(f"Language {language!r} not in tokenizer")
        return token

    @property
    def language_token(self) -> int:
        if self.language is None:
            raise ValueError("This tokenizer has no language configured")
        return self.to_language_token(self.language)

    @property
    def all_language_tokens(self) -> Tuple[int, ...]:
        return tuple(self.special_tokens[f"<|{lang}|>"] for lang in self.languages)

    @property
    def all_language_codes(self) -> Tuple[str, ...]:
        return tuple(self.languages)

    @property
    def sot_sequence(self) -> Tuple[int, ...]:
        seq = [self.sot]
        if self.language is not None:
            seq.append(self.language_token)
        if self.task is not None:
            seq.append(self.transcribe if self.task == "transcribe" else self.translate)
        return tuple(seq)

    @property
    def sot_sequence_including_notimestamps(self) -> Tuple[int, ...]:
        return tuple(list(self.sot_sequence) + [self.no_timestamps])

    @cached_property
    def non_speech_tokens(self) -> Tuple[int, ...]:
        """Text tokens that are only symbols (music notes, brackets, ...), useful to suppress.

        As in Whisper, a hyphen or apostrophe *inside* a word ("well-known", "don't")
        stays allowed; only stand-alone ones (a piece starting with the word marker) are
        suppressed.
        """
        symbols = set('"#()*+/:;<=>@[\\]^_`{|}~\u300c\u300d\u300e\u300f') | set("\u2669\u266a\u266b\u266c\u266d\u266e\u266f")
        word_internal_ok = {"-", "'"}
        result = set()
        for i in range(self.n_text_tokens):
            raw = self.sp.IdToPiece(i)
            if raw.startswith("<") and raw.endswith(">"):  # <unk>, byte pieces
                continue
            piece = raw.replace("\u2581", "")
            if not piece:
                continue
            if all(ch in symbols for ch in piece):
                result.add(i)
            elif all(ch in symbols | word_internal_ok for ch in piece) and (
                    raw.startswith("\u2581") or len(piece) > 1):
                result.add(i)  # " -", "--", " '", "''"
        return tuple(sorted(result))

    # -- encode / decode ----------------------------------------------------
    def encode(self, text: str) -> List[int]:
        return list(self.sp.EncodeAsIds(text))

    def decode(self, tokens: Sequence[int]) -> str:
        """Decode text tokens; special and timestamp tokens are dropped."""
        text_tokens = [int(t) for t in tokens if 0 <= int(t) < self.n_text_tokens]
        return self.sp.DecodeIds(text_tokens)

    def decode_with_timestamps(self, tokens: Sequence[int]) -> str:
        """Decode, rendering timestamp tokens inline as ``<|1.08|>``."""
        out: List[str] = []
        buf: List[int] = []
        for t in tokens:
            t = int(t)
            if t >= self.timestamp_begin:
                if buf:
                    out.append(self.sp.DecodeIds(buf))
                    buf = []
                out.append(f"<|{(t - self.timestamp_begin) * 0.02:.2f}|>")
            elif t < self.n_text_tokens:
                buf.append(t)
            else:
                if buf:
                    out.append(self.sp.DecodeIds(buf))
                    buf = []
                out.append(self._id_to_special.get(t, ""))
        if buf:
            out.append(self.sp.DecodeIds(buf))
        return "".join(out)

    def id_to_token(self, token: int) -> str:
        if token < self.n_text_tokens:
            return self.sp.IdToPiece(token)
        if token >= self.timestamp_begin:
            return f"<|{(token - self.timestamp_begin) * 0.02:.2f}|>"
        return self._id_to_special[token]

    def timestamp_token(self, seconds: float) -> int:
        k = int(round(seconds / 0.02))
        k = max(0, min(N_TIMESTAMPS - 1, k))
        return self.timestamp_begin + k

    def split_to_word_tokens(self, tokens: List[int]) -> Tuple[List[str], List[List[int]]]:
        """Group text tokens into words (pieces starting with ``▁`` begin a new word)."""
        words: List[str] = []
        word_tokens: List[List[int]] = []
        for t in tokens:
            if t >= self.eot:
                continue
            piece = self.sp.IdToPiece(t)
            if piece.startswith("\u2581") or not word_tokens or (
                len(piece) == 1 and piece in string.punctuation
            ):
                word_tokens.append([t])
            else:
                word_tokens[-1].append(t)
        for wt in word_tokens:
            words.append(self.sp.DecodeIds(wt) if not words else " " + self.sp.DecodeIds(wt).lstrip())
        return words, word_tokens

    # -- persistence --------------------------------------------------------
    def state_dict(self) -> dict:
        return {"sp_model_proto": self.sp_model_proto, "languages": list(self.languages)}

    @classmethod
    def from_state_dict(cls, state: dict, **kwargs) -> "Tokenizer":
        return cls(state["sp_model_proto"], languages=tuple(state["languages"]), **kwargs)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(self.sp_model_proto)
