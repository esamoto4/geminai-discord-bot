"""Local, offline wake-word detection (no quota while silent).

Privacy contract: while the bot is silent, Discord audio frames are processed
only in RAM on the host running the bot (sherpa-onnx keyword spotting, fully
offline). Nothing is recorded, stored, or transmitted anywhere until the
wake word (or /ask) opens a backend session.

The spoken phrase stays Arabic («يا جيميناي / جيميناي»); the detector is the
tiny English GigaSpeech KWS model (~5 MB int8, vs ~318 MB for the old Vosk
Arabic model that OOM-killed the bot on Render Free 512 MB), so the keyword
list approximates the Arabic pronunciation with English BPE tokens
(GEMINI / GEMINAI / JEMINAI ...). Accuracy for Arabic-accented speech is
therefore not guaranteed; /ask always remains as fallback.
"""
from __future__ import annotations

import logging
import os
import re
import time
import tempfile
import threading
import unicodedata
from array import array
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


# BPE token lines for sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.
# Base forms from sherpa-onnx-cli text2token (bpe); extra forms hand-built
# from the same token inventory (all tokens verified present in tokens.txt)
# to cover how Arabic «(يا) جيميناي» (jee-mee-NAY) actually lands in an
# English acoustic model: JEEMINAI / JIMINAI / JEMENAI / GEEMINAI / ...NAY.
# Live 2027-01-01: /ask worked but «يا جيميناي» never triggered at
# score 2.0 / threshold 0.25, so defaults are now score 3.0 / threshold
# 0.12 (env-tunable, see _keyword_lines). Arabic-TTS tests showed no false
# wakes on Arabic/English negatives or silence at these settings.
DEFAULT_KEYWORDS = (
    ("GEMINI", "▁G E M IN I"),
    ("YA_GEMINI", "▁ Y A ▁G E M IN I"),
    ("GEMINAI", "▁G E M IN A I"),
    ("YA_GEMINAI", "▁ Y A ▁G E M IN A I"),
    ("JEMINAI", "▁JE M IN A I"),
    ("YA_JEMINAI", "▁ Y A ▁JE M IN A I"),
    ("JEMINI", "▁JE M IN I"),
    ("YA_JEMINI", "▁ Y A ▁JE M IN I"),
    ("JEEMINAI", "▁JE E M IN A I"),
    ("YA_JEEMINAI", "▁ Y A ▁JE E M IN A I"),
    ("JIMINAI", "▁JE I M IN A I"),
    ("YA_JIMINAI", "▁ Y A ▁JE I M IN A I"),
    ("JEMENAI", "▁JE ME N A I"),
    ("YA_JEMENAI", "▁ Y A ▁JE ME N A I"),
    ("GEEMINAI", "▁G E E M IN A I"),
    ("YA_GEEMINAI", "▁ Y A ▁G E E M IN A I"),
    ("JEMINAY", "▁JE M IN A Y"),
    ("YA_JEMINAY", "▁ Y A ▁JE M IN A Y"),
    ("JIMINI", "▁JE I M IN I"),
    ("YA_JIMINI", "▁ Y A ▁JE I M IN I"),
)

DEFAULT_KEYWORDS_SCORE = 3.0
DEFAULT_KEYWORDS_THRESHOLD = 0.12


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def keyword_score() -> float:
    return _env_float("WAKE_KEYWORDS_SCORE", DEFAULT_KEYWORDS_SCORE)


def keyword_threshold() -> float:
    return _env_float("WAKE_KEYWORDS_THRESHOLD", DEFAULT_KEYWORDS_THRESHOLD)


def _keyword_lines(score: float, threshold: float) -> tuple[str, ...]:
    return tuple(
        f"{tokens} :{score:g} #{threshold:g} @{tag}"
        for tag, tokens in DEFAULT_KEYWORDS
    )


DEFAULT_KEYWORD_LINES = _keyword_lines(
    DEFAULT_KEYWORDS_SCORE, DEFAULT_KEYWORDS_THRESHOLD
)

_MODEL_FILES = {
    "encoder": "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "decoder": "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    "joiner": "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "tokens": "tokens.txt",
}

# One shared KeywordSpotter per model dir for the whole process: each guild
# session only creates a lightweight stream, so joining more guilds does not
# reload the model (the old per-session Vosk load caused the OOM restart).
_SPOTTERS: dict = {}
_SPOTTERS_LOCK = threading.Lock()


def _keywords_file(score: float, threshold: float) -> str:
    """Write keyword lines (env-tuned score/threshold) to a temp file.

    Per-line :score/#threshold override the spotter-wide defaults in
    sherpa-onnx, so the env values must be baked into the lines themselves
    or WAKE_KEYWORDS_* would silently do nothing (the old bug)."""
    fd, path = tempfile.mkstemp(prefix="geminai-keywords-", suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_keyword_lines(score, threshold)) + "\n")
    return path


def _get_spotter(model_path: str, keywords_file: Optional[str]):
    score, threshold = keyword_score(), keyword_threshold()
    cache_key = (model_path, keywords_file, score, threshold)
    with _SPOTTERS_LOCK:
        cached = _SPOTTERS.get(cache_key)
        if cached is not None:
            return cached
        import sherpa_onnx

        spotter = sherpa_onnx.KeywordSpotter(
            tokens=os.path.join(model_path, _MODEL_FILES["tokens"]),
            encoder=os.path.join(model_path, _MODEL_FILES["encoder"]),
            decoder=os.path.join(model_path, _MODEL_FILES["decoder"]),
            joiner=os.path.join(model_path, _MODEL_FILES["joiner"]),
            keywords_file=keywords_file or _keywords_file(score, threshold),
            num_threads=1,  # Render Free is 0.1 CPU; more threads only add RAM
            max_active_paths=4,
            keywords_score=score,
            keywords_threshold=threshold,
            num_trailing_blanks=2,  # keywords overlap (GEMINAI inside YA GEMINAI)
            provider="cpu",
        )
        _SPOTTERS[cache_key] = spotter
        return spotter


class SherpaWakeListener:
    """Offline sherpa-onnx keyword spotter fed 16 kHz mono PCM16 while silent.

    Gracefully unavailable (``available == False`` with ``reason``) when the
    ``sherpa-onnx`` package or the KWS model is missing; the bot then falls
    back to command-only activation (/ask).
    """

    def __init__(
        self,
        model_path: Optional[str],
        wake_words: Iterable[str] = DEFAULT_WAKE_WORDS,
        cooldown_s: float = 5.0,
        keywords_file: Optional[str] = None,
    ) -> None:
        self.detector = WakeWordDetector(wake_words, cooldown_s)
        self.available = False
        self.reason = ""
        self._spotter = None
        self._stream = None
        self._lock = threading.Lock()
        # Diagnostics for /status + AGC state (quiet Discord mics were a
        # likely live-miss cause: TTS at 3% gain never triggers, at full
        # gain it triggers even at the old threshold).
        self.stats = {
            "chunks_fed": 0,
            "seconds_fed": 0.0,
            "triggers": 0,
            "last_keyword": "",
            "last_trigger_at": None,  # time.monotonic()
            "last_peak": 0.0,
            "gain": 1.0,
        }
        self._gain = 1.0
        if not model_path:
            self.reason = "SHERPA_KWS_MODEL_PATH غير مضبوط"
            return
        missing = [
            name for name in _MODEL_FILES.values()
            if not os.path.isfile(os.path.join(model_path, name))
        ]
        if missing:
            self.reason = f"نموذج sherpa KWS ناقص في {model_path}: {', '.join(missing)}"
            return
        try:
            self._spotter = _get_spotter(model_path, keywords_file)
            self._stream = self._spotter.create_stream()
            self.available = True
        except ImportError:
            self.reason = "حزمة sherpa-onnx غير مثبتة (pip install -r requirements-wake.txt)"
        except Exception as exc:  # corrupt model etc.
            self.reason = f"تعذر تحميل نموذج sherpa KWS: {exc!r}"
            log.warning("sherpa KWS unavailable: %s", self.reason)

    def feed_pcm16k(self, pcm_16k_mono: bytes) -> bool:
        """Feed silent-state audio (RAM only). True => wake word heard."""
        if not self.available or self._spotter is None or self._stream is None:
            return False
        if len(pcm_16k_mono) < 2:
            return False
        samples = array("h")
        samples.frombytes(pcm_16k_mono[: len(pcm_16k_mono) - (len(pcm_16k_mono) % 2)])
        floats = [s / 32768.0 for s in samples]
        floats = self._apply_agc(floats)
        self.stats["chunks_fed"] += 1
        self.stats["seconds_fed"] += len(floats) / 16000.0
        heard = ""
        with self._lock:
            try:
                self._stream.accept_waveform(16000, floats)
                while self._spotter.is_ready(self._stream):
                    self._spotter.decode_stream(self._stream)
                    heard = self._spotter.get_result(self._stream) or heard
                    if heard:
                        self._spotter.reset_stream(self._stream)
                        break
            except Exception as exc:
                log.warning("sherpa KWS feed failed: %r", exc)
                return False
        if not heard:
            return False
        self.stats["triggers"] += 1
        self.stats["last_keyword"] = heard
        self.stats["last_trigger_at"] = time.monotonic()
        log.info("sherpa KWS heard keyword %s", heard)
        # Reuse the transcript detector purely for its cooldown guard.
        phrase = "جيميناي" if "جيميناي" in self.detector.wake_words else self.detector.wake_words[0]
        return self.detector.feed_transcript(phrase)

    def _apply_agc(self, floats: list) -> list:
        """Boost quiet speech toward a healthy peak; never attenuate.

        Fast attack / slow release so gain does not pump inside a word.
        Near-silence (peak <= 0.004, ~-48 dBFS) is left alone so room
        noise is not amplified into false wakes."""
        if not floats:
            return floats
        peak = max(abs(v) for v in floats)
        self.stats["last_peak"] = peak
        if peak > 0.004:
            desired = min(16.0, max(1.0, 0.35 / peak))
            if desired > self._gain:
                self._gain = desired  # fast attack: word onset matters
            else:
                self._gain += (desired - self._gain) * 0.1  # slow release
        else:
            self._gain += (1.0 - self._gain) * 0.05
        self.stats["gain"] = self._gain
        if self._gain <= 1.01:
            return floats
        g = self._gain
        return [max(-1.0, min(1.0, v * g)) for v in floats]

    def reset(self) -> None:
        if self._spotter is not None and self._stream is not None:
            with self._lock:
                try:
                    self._spotter.reset_stream(self._stream)
                except Exception:
                    pass
        self.detector.reset_cooldown()


# Backwards-compatible alias (old name from the Vosk implementation).
VoskWakeListener = SherpaWakeListener


def create_wake_listener() -> SherpaWakeListener:
    return SherpaWakeListener(
        model_path=(
            os.environ.get("SHERPA_KWS_MODEL_PATH", "").strip()
            or os.environ.get("KWS_MODEL_PATH", "").strip()
            or None
        ),
        wake_words=parse_wake_words(os.environ.get("WAKE_WORDS")),
        cooldown_s=float(os.environ.get("WAKE_COOLDOWN_S", "5")),
        keywords_file=os.environ.get("SHERPA_KWS_KEYWORDS_FILE", "").strip() or None,
    )
