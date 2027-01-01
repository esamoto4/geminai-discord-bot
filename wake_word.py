"""Local, offline Arabic wake-word detection (no Qwen quota while silent).

Privacy contract: while the bot is silent, Discord audio frames are processed
only in RAM on the host running the bot (Vosk, fully offline). Nothing is
recorded, stored, or transmitted anywhere until the wake word (or /ask)
opens a backend session.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
from typing import Callable, Iterable, Optional

log = logging.getLogger("wake_word")

DEFAULT_WAKE_WORDS = ("جيميناي", "يا جيميناي", "جمناي", "يا جمناي", "جيميني", "يا جيميني")
DEFAULT_HUSH_PHRASES = ("اسكت", "اسكتي", "سكّت", "وقف كلام")

_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
_PUNCT = re.compile(r"[^\w\s؀-ۿ]", re.UNICODE)
_UNIFY = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for keyword matching (diacritics, hamza forms)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_UNIFY)
    text = _PUNCT.sub(" ", text.lower())
    return " ".join(text.split())


def parse_wake_words(raw: Optional[str]) -> tuple[str, ...]:
    if not raw or not raw.strip():
        return DEFAULT_WAKE_WORDS
    words = tuple(w.strip() for w in raw.split(",") if w.strip())
    return words or DEFAULT_WAKE_WORDS


def contains_phrase(text: str, phrases: Iterable[str]) -> bool:
    """True if any phrase appears as whole tokens in normalized text."""
    tokens = normalize_arabic(text).split()
    if not tokens:
        return False
    for phrase in phrases:
        ptoks = normalize_arabic(phrase).split()
        if not ptoks or len(ptoks) > len(tokens):
            continue
        for i in range(len(tokens) - len(ptoks) + 1):
            if tokens[i : i + len(ptoks)] == ptoks:
                return True
    return False


class WakeWordDetector:
    """Transcript-level wake-word matcher with cooldown (false-positive guard)."""

    def __init__(
        self,
        wake_words: Iterable[str] = DEFAULT_WAKE_WORDS,
        cooldown_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.wake_words = tuple(wake_words) or DEFAULT_WAKE_WORDS
        self.cooldown_s = max(0.0, cooldown_s)
        self._clock = clock
        self._last_trigger_at: Optional[float] = None

    def feed_transcript(self, text: str) -> bool:
        """Return True once per wake-word utterance (cooldown suppresses repeats
        from partial transcripts of the same utterance)."""
        if not contains_phrase(text, self.wake_words):
            return False
        now = self._clock()
        if self._last_trigger_at is not None and now - self._last_trigger_at < self.cooldown_s:
            return False
        self._last_trigger_at = now
        return True

    def reset_cooldown(self) -> None:
        self._last_trigger_at = None


class VoskWakeListener:
    """Offline Vosk recognizer fed 16 kHz mono PCM16 while the bot is silent.

    Gracefully unavailable (``available == False`` with ``reason``) when the
    ``vosk`` package or the Arabic model is missing; the bot then falls back
    to command-only activation (/ask).
    """

    def __init__(
        self,
        model_path: Optional[str],
        wake_words: Iterable[str] = DEFAULT_WAKE_WORDS,
        cooldown_s: float = 5.0,
    ) -> None:
        self.detector = WakeWordDetector(wake_words, cooldown_s)
        self.available = False
        self.reason = ""
        self._recognizer = None
        if not model_path:
            self.reason = "VOSK_MODEL_PATH غير مضبوط"
            return
        if not os.path.isdir(model_path):
            self.reason = f"مجلد نموذج Vosk غير موجود: {model_path}"
            return
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError:
            self.reason = "حزمة vosk غير مثبتة (pip install -r requirements-wake.txt)"
            return
        try:
            SetLogLevel(-1)
            model = Model(model_path)
            # Grammar-restricted recognition sharply cuts false positives:
            # the recognizer can only output the wake words or [unk].
            grammar = json.dumps([*self.detector.wake_words, "[unk]"], ensure_ascii=False)
            try:
                self._recognizer = KaldiRecognizer(model, 16000, grammar)
            except Exception:
                self._recognizer = KaldiRecognizer(model, 16000)
            self.available = True
        except Exception as exc:  # corrupt model etc.
            self.reason = f"تعذر تحميل نموذج Vosk: {exc!r}"
            log.warning("Vosk unavailable: %s", self.reason)

    def feed_pcm16k(self, pcm_16k_mono: bytes) -> bool:
        """Feed silent-state audio (RAM only). True => wake word heard."""
        if not self.available or self._recognizer is None or not pcm_16k_mono:
            return False
        try:
            if self._recognizer.AcceptWaveform(pcm_16k_mono):
                text = json.loads(self._recognizer.Result()).get("text", "")
            else:
                text = json.loads(self._recognizer.PartialResult()).get("partial", "")
        except Exception as exc:
            log.warning("Vosk feed failed: %r", exc)
            return False
        return self.detector.feed_transcript(text)

    def reset(self) -> None:
        if self._recognizer is not None:
            try:
                self._recognizer.Reset()
            except Exception:
                pass
        self.detector.reset_cooldown()


def create_wake_listener() -> VoskWakeListener:
    return VoskWakeListener(
        model_path=os.environ.get("VOSK_MODEL_PATH", "").strip() or None,
        wake_words=parse_wake_words(os.environ.get("WAKE_WORDS")),
        cooldown_s=float(os.environ.get("WAKE_COOLDOWN_S", "5")),
    )
