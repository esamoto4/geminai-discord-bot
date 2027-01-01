#!/usr/bin/env python3
"""Discord voice bot «عماد» -> Gemini Live (default, free tier) or Qwen-Audio-4-Live.

Behaviour contract (quota protection first):
- The bot can stay in the voice room 24/7. While silent there is NO backend
  WebSocket session at all, so zero free-quota use. Silent audio is only
  processed locally (offline sherpa-onnx keyword spotting for «عماد / يا عماد»,
  old «محمود»/«جيميناي» still work),
  in RAM, never recorded/stored/transmitted.
- Gemini: /ask or the wake word opens a session WINDOW up to 30 minutes
  (MAX_SESSION_S=1800) with many questions reusing the same session.
  Room audio is locally gated: streamed to Gemini only during an active
  turn (wake//ask until answer completes + TURN_GRACE_S follow-up grace);
  between turns audio goes only to the local wake spotter and Gemini
  cannot hear or interject. Window closes on /hush, spoken «اسكت»,
  SESSION_IDLE_CLOSE_S (default 300s) without a turn, 30-min max, or leave.
  Connection lifetime ~10 min is handled by session resumption; each
  reconnect may count as another free-tier request.
- Qwen backend is unchanged: session opens on /ask/wake, closes after
  IDLE_TIMEOUT_S (20s) silence or MAX_SESSION_S (600s).
- On startup the bot auto-joins voice: the DISCORD_GUILD_ID +
  DISCORD_VOICE_CHANNEL_ID channel if both are set, otherwise the first
  guild's voice channel named "Lobby" (else first with members, else first
  voice channel). It rejoins after disconnects/restarts with exponential
  backoff, unless someone ran /leave, which pauses auto-rejoin until
  /join or a restart.
- Secrets come only from environment variables; nothing is hardcoded/logged.

Commands work both as slash commands (/join ...) and text commands (!join ...).
"""
from __future__ import annotations

import asyncio
import collections
import logging
import math
import os
import struct
import threading
import time
from typing import Optional

import discord
from discord.ext import commands

try:
    from discord.ext import voice_recv
except ImportError:  # pragma: no cover - handled with a clear message at runtime
    voice_recv = None

from audio_utils import (
    DISCORD_FRAME_BYTES,
    discord_frame_to_qwen,
    mix_stereo_frames,
    qwen_output_to_discord,
    rms,
)
from gemini_client import DEFAULT_MODEL as GEMINI_DEFAULT_MODEL
from gemini_client import DEFAULT_VOICE as GEMINI_DEFAULT_VOICE
from gemini_client import FALLBACK_MODELS as GEMINI_FALLBACK_MODELS
from gemini_client import FREE_RPD, FREE_RPM, FREE_TPM, GeminiLiveSession
from qwen_client import QwenLiveSession
from qwen_client import extract_input_transcript as qwen_input_transcript
from state import Action, BotState, QuotaGate, SessionWindow, backoff_delay, quota_used_percent
from wake_word import DEFAULT_HUSH_PHRASES, contains_phrase, create_wake_listener

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("discord_voice_bot")

# ------------------------------------------------- voice-recv DAVE / Opus fix
# Discord made DAVE E2EE mandatory (Mar 2026). discord.py 2.7 negotiates it
# and can *send*, but discord-ext-voice-recv (latest 0.5.2a179) only removes
# the transport layer and feeds still-DAVE-encrypted frames to Opus, which
# raises OpusError("corrupted stream") and kills its PacketRouter thread —
# after that the bot hears nothing (wake word and /ask alike, same sink).
# Patch: DAVE-decrypt each frame with discord.py's own session before Opus,
# turn any undecryptable/corrupt packet into 20 ms of silence, and make the
# router loop survive per-decoder errors. Verified against discord.py 2.7.1
# + voice-recv 0.5.2a179 + davey (decrypt(user_id, MediaType.audio, packet)).
#
# Root cause of NoDecryptorForUser (live, Jan 2027): davey 0.2 changed the
# transition API — process_commit()/process_welcome() no longer install keys;
# DaveSession.prepare_transition(tid, version) must be called afterwards and
# execute_transition(tid) on opcode 22 (immediately for tid 0) before any
# per-user decryptor exists. discord.py 2.7.1 never calls either (it only
# tracks pending transitions and sends transition-ready), so the session
# stayed not-ready forever: first UnencryptedWhenPassthroughDisabled, then
# NoDecryptorForUser on every packet, dave_ok=0. The gateway patch below
# supplies the missing prepare (before transition-ready is sent) + execute.
VOICE_RECV_STATS = {"dave_ok": 0, "passthrough_ok": 0, "dave_fail": 0,
                    "unknown_ssrc": 0, "opus_skip": 0}
_VOICE_STATS_LOCK = threading.Lock()
_OPUS_SILENCE_FRAME = b"\xf8\xff\xfe"  # voice_recv.rtp.OPUS_SILENCE
_SILENCE_PCM = b"\x00" * DISCORD_FRAME_BYTES


def _voice_stat(name: str) -> int:
    with _VOICE_STATS_LOCK:
        VOICE_RECV_STATS[name] += 1
        return VOICE_RECV_STATS[name]


def _dave_session_diag(session) -> str:
    """One-line DAVE session state for logs/status (ids only, no secrets)."""
    if session is None:
        return "session=none"
    try:
        users = session.get_user_ids()
    except Exception:
        users = "?"
    return (f"ready={getattr(session, 'ready', '?')} "
            f"status={getattr(session, 'status', '?')} "
            f"epoch={getattr(session, 'epoch', '?')} "
            f"can_encrypt={getattr(session, 'can_encrypt', '?')} "
            f"group_users={users}")


# transition_ids we already prepared per DaveSession (id(session) -> {tid})
_DAVE_PREPARED: dict = {}


def _dave_prepare(session, transition_id: int, protocol_version: int) -> bool:
    """prepare_transition once per tid; log session state. Never raises."""
    if session is None or not hasattr(session, "prepare_transition"):
        return False
    prepared = _DAVE_PREPARED.setdefault(id(session), set())
    if transition_id in prepared:
        return True
    try:
        session.prepare_transition(int(transition_id), int(protocol_version))
    except Exception as exc:
        log.warning("DAVE prepare_transition(tid=%s, v=%s) failed: %r; %s",
                    transition_id, protocol_version, exc,
                    _dave_session_diag(session))
        return False
    prepared.add(transition_id)
    log.info("DAVE transition prepared tid=%s v=%s; %s",
             transition_id, protocol_version, _dave_session_diag(session))
    return True


def _dave_execute(session, transition_id: int) -> bool:
    """execute_transition; this is what creates per-user decryptors."""
    if session is None or not hasattr(session, "execute_transition"):
        return False
    try:
        done = session.execute_transition(int(transition_id))
    except Exception as exc:
        log.warning("DAVE execute_transition(tid=%s) failed: %r; %s",
                    transition_id, exc, _dave_session_diag(session))
        return False
    _DAVE_PREPARED.get(id(session), set()).discard(transition_id)
    log.info("DAVE transition executed tid=%s applied=%s; %s",
             transition_id, done, _dave_session_diag(session))
    return bool(done)


def _dave_decrypt_packet(decoder, packet) -> bool:
    """In-place DAVE-decrypt packet.decrypted_data; silence on any failure.

    Never raises: this runs on voice-recv's router thread, where an escaping
    exception ends all receiving. Returns True for a plaintext passthrough
    frame (UnencryptedWhenPassthroughDisabled: sender sent plain Opus while
    our DAVE session has passthrough disabled) so the caller can decode it
    directly and count it only once Opus actually accepts it.
    """
    data = getattr(packet, "decrypted_data", None) or b""
    if not packet or len(data) <= 3 or data == _OPUS_SILENCE_FRAME:
        return False
    try:
        vc = decoder.sink.voice_client
        state = getattr(vc, "_connection", None)
        version = getattr(state, "dave_protocol_version", 0) or 0
        session = getattr(state, "dave_session", None)
        if version <= 0:
            return False  # non-DAVE (e.g. stage channel): already plaintext
        if session is None:
            raise LookupError("DAVE session not ready")
        user_id = getattr(decoder, "_cached_id", None)
        if not user_id and vc is not None and hasattr(vc, "_get_id_from_ssrc"):
            user_id = vc._get_id_from_ssrc(decoder.ssrc)
        if not user_id:
            _voice_stat("unknown_ssrc")
            raise LookupError(f"no user mapped to ssrc {decoder.ssrc}")
        import davey  # discord.py[voice] dependency; local to keep import cheap

        plain = session.decrypt(int(user_id), davey.MediaType.audio, data)
        if not plain:
            raise LookupError("DAVE decrypt returned empty frame")
        packet.decrypted_data = plain
        if _voice_stat("dave_ok") == 1:
            log.info("DAVE receive decrypt working (first frame, user %s)", user_id)
    except Exception as exc:
        if "unencrypted" in repr(exc).lower():
            return True  # passthrough frame: plaintext Opus, decode as-is
        packet.decrypted_data = _OPUS_SILENCE_FRAME
        count = _voice_stat("dave_fail")
        if count % 50 == 1:
            _sess = None
            try:
                _sess = decoder.sink.voice_client._connection.dave_session
            except Exception:
                pass
            log.warning("DAVE decrypt failed (#%d, ssrc %s): %r; %s",
                        count, getattr(decoder, "ssrc", "?"), exc,
                        _dave_session_diag(_sess))
    return False


def _safe_decode_packet(original, decoder, packet):
    """DAVE-decrypt, then decode; corrupt packets become silence, never raise."""
    passthrough = _dave_decrypt_packet(decoder, packet)
    try:
        result = original(decoder, packet)
        if passthrough and _voice_stat("passthrough_ok") == 1:
            log.info("DAVE passthrough plain-Opus decode working (first frame)")
        return result
    except Exception as exc:  # discord.opus.OpusError and friends
        count = _voice_stat("opus_skip")
        if count % 50 == 1:
            log.warning("Opus decode skipped corrupt packet (#%d, ssrc %s): %r",
                        count, getattr(decoder, "ssrc", "?"), exc)
        # A corrupted stream can poison decoder state; start fresh.
        try:
            from discord.ext.voice_recv.opus import Decoder as _VrDecoder

            decoder._decoder = _VrDecoder()
        except Exception:
            pass
        return packet, _SILENCE_PCM


def _install_voice_recv_patches() -> bool:
    """Idempotently patch voice-recv PacketDecoder + PacketRouter loop."""
    if voice_recv is None:
        return False
    try:
        from discord.ext.voice_recv import opus as _vr_opus
        from discord.ext.voice_recv import router as _vr_router
    except Exception as exc:  # pragma: no cover - version drift guard
        log.warning("voice-recv patch unavailable: %r", exc)
        return False
    decoder_cls = _vr_opus.PacketDecoder
    if not getattr(decoder_cls._decode_packet, "_geminai_patched", False):
        original = decoder_cls._decode_packet

        def _patched_decode(self, packet, _orig=original):
            return _safe_decode_packet(_orig, self, packet)

        _patched_decode._geminai_patched = True  # type: ignore[attr-defined]
        decoder_cls._decode_packet = _patched_decode
    router_cls = _vr_router.PacketRouter
    if not getattr(router_cls._do_run, "_geminai_patched", False):

        def _safe_do_run(self):
            # Same as upstream _do_run, but one bad decoder/sink write must
            # not kill receiving for everyone.
            while not self._end_thread.is_set():
                self.waiter.wait()
                with self._lock:
                    for decoder in list(self.waiter.items):
                        try:
                            data = decoder.pop_data()
                            if data is not None:
                                self.sink.write(data.source, data)
                        except Exception as exc:
                            count = _voice_stat("opus_skip")
                            if count % 50 == 1:
                                log.warning("PacketRouter skipped bad packet (#%d): %r",
                                            count, exc)

        _safe_do_run._geminai_patched = True  # type: ignore[attr-defined]
        router_cls._do_run = _safe_do_run
    _install_dave_transition_patches()
    log.info("voice-recv DAVE/Opus patch installed")
    return True


def _install_dave_transition_patches() -> bool:
    """Supply davey>=0.2 prepare/execute_transition calls discord.py omits.

    - send_transition_ready: prepare BEFORE telling the gateway we are
      ready (discord.py calls it right after process_commit/process_welcome
      and after opcode 21), so opcode 22 cannot arrive before keys are staged.
    - VoiceConnectionState._execute_transition: prepare first if needed
      (tid 0 executes immediately, no ready/opcode 22), then execute the
      session transition — this activates the epoch keys and creates the
      per-user decryptors decrypt() needs.
    - received_binary_message: commit/welcome with tid 0 never sends ready,
      so prepare+execute right after upstream processes it.
    Idempotent; every step logs session state and never breaks the gateway.
    """
    try:
        from discord.gateway import DiscordVoiceWebSocket
        from discord.voice_state import VoiceConnectionState
    except Exception as exc:  # pragma: no cover - version drift guard
        log.warning("DAVE transition patch unavailable: %r", exc)
        return False

    ws_cls = DiscordVoiceWebSocket
    if not getattr(ws_cls.send_transition_ready, "_geminai_patched", False):
        orig_ready = ws_cls.send_transition_ready

        async def _patched_ready(self, transition_id, _orig=orig_ready):
            try:
                state = self._connection
                version = state.dave_pending_transitions.get(
                    transition_id, state.dave_protocol_version)
                _dave_prepare(state.dave_session, transition_id, version)
            except Exception as exc:
                log.warning("DAVE prepare before ready failed: %r", exc)
            return await _orig(self, transition_id)

        _patched_ready._geminai_patched = True  # type: ignore[attr-defined]
        ws_cls.send_transition_ready = _patched_ready

    if not getattr(ws_cls.received_binary_message, "_geminai_patched", False):
        orig_binary = ws_cls.received_binary_message

        async def _patched_binary(self, msg, _orig=orig_binary):
            await _orig(self, msg)
            try:
                # msg: seq(2) + opcode(1) + [transition_id(2) + payload]
                if len(msg) >= 5 and msg[2] in (29, 30):  # commit / welcome
                    transition_id = struct.unpack_from(">H", msg, 3)[0]
                    state = self._connection
                    log.info("DAVE %s processed tid=%s; %s",
                             "commit" if msg[2] == 29 else "welcome",
                             transition_id,
                             _dave_session_diag(state.dave_session))
                    if transition_id == 0:
                        await state._execute_transition(0)
            except Exception as exc:
                log.warning("DAVE binary transition hook failed: %r", exc)

        _patched_binary._geminai_patched = True  # type: ignore[attr-defined]
        ws_cls.received_binary_message = _patched_binary

    state_cls = VoiceConnectionState
    if not getattr(state_cls._execute_transition, "_geminai_patched", False):
        orig_execute = state_cls._execute_transition

        async def _patched_execute(self, transition_id, _orig=orig_execute):
            session = getattr(self, "dave_session", None)
            version = self.dave_pending_transitions.get(
                transition_id, self.dave_protocol_version)
            # tid 0 (init/reset/downgrade) and any execute that somehow
            # arrives unprepared: stage keys before switching to them.
            _dave_prepare(session, transition_id, version)
            await _orig(self, transition_id)
            _dave_execute(session, transition_id)

        _patched_execute._geminai_patched = True  # type: ignore[attr-defined]
        state_cls._execute_transition = _patched_execute
    log.info("DAVE transition patch installed (prepare/execute)")
    return True


_install_voice_recv_patches()


def _load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader (systemd EnvironmentFile also works). No override."""
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


_load_dotenv()

IDLE_TIMEOUT_S = float(os.environ.get("IDLE_TIMEOUT_S", "20"))  # Qwen only
VOICE_BACKEND = os.environ.get("VOICE_BACKEND", "gemini").strip().lower()
if VOICE_BACKEND not in ("gemini", "qwen"):
    log.warning("VOICE_BACKEND=%r unknown; falling back to gemini", VOICE_BACKEND)
    VOICE_BACKEND = "gemini"
MAX_SESSION_S = float(os.environ.get(
    "MAX_SESSION_S", "1800" if VOICE_BACKEND == "gemini" else "600"))
SESSION_IDLE_CLOSE_S = float(os.environ.get("SESSION_IDLE_CLOSE_S", "300"))
TURN_GRACE_S = float(os.environ.get("TURN_GRACE_S", "10"))
TURN_IDLE_GATE_S = float(os.environ.get("TURN_IDLE_GATE_S", "30"))
SPEECH_RMS_THRESHOLD = float(os.environ.get("SPEECH_RMS_THRESHOLD", "350"))
BARGE_IN_MS = float(os.environ.get("BARGE_IN_MS", "300"))
GEMINI_LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", GEMINI_DEFAULT_MODEL).strip() or GEMINI_DEFAULT_MODEL
GEMINI_FALLBACKS = tuple(
    m.strip() for m in os.environ.get(
        "GEMINI_FALLBACK_MODELS", ",".join(GEMINI_FALLBACK_MODELS)).split(",")
    if m.strip() and m.strip() != GEMINI_LIVE_MODEL
)
BACKEND_LABEL = "Gemini" if VOICE_BACKEND == "gemini" else "Qwen"


def env_or_none(name: str) -> Optional[str]:
    value = os.environ.get(name, "").strip()
    return value or None


# Male prebuilt voice by default (Puck); GEMINI_VOICE env overrides.
GEMINI_VOICE = env_or_none("GEMINI_VOICE") or GEMINI_DEFAULT_VOICE


def env_int_or_none(name: str) -> Optional[int]:
    value = env_or_none(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        log.warning("%s is not a numeric ID; ignoring", name)
        return None


CONFIG_GUILD_ID = env_int_or_none("DISCORD_GUILD_ID")
CONFIG_VOICE_CHANNEL_ID = env_int_or_none("DISCORD_VOICE_CHANNEL_ID")
CONFIG_TEXT_CHANNEL_ID = env_int_or_none("DISCORD_TEXT_CHANNEL_ID")


def _beep_pcm(freq: float = 880.0, ms: int = 140) -> bytes:
    """Short confirmation beep, Discord format (48 kHz stereo PCM16)."""
    n = 48000 * ms // 1000
    frames = []
    for i in range(n):
        env = min(1.0, i / 480, (n - i) / 480)
        sample = int(9000 * env * math.sin(2 * math.pi * freq * i / 48000))
        frames.append(struct.pack("<hh", sample, sample))
    return b"".join(frames)


WAKE_BEEP = _beep_pcm()

# Spoken wake acknowledgement «إيه، معك» (~0.8 s, male voice), pregenerated
# as raw Discord-format PCM (48 kHz stereo PCM16) in wake_ack.pcm beside
# this file, so Essam hears the bot heard him instead of just a beep.
# Played immediately on wake activation; the gate stays open for his
# question. Missing/corrupt file falls back to the beep.
WAKE_ACK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wake_ack.pcm")


def _load_wake_ack(path: str = WAKE_ACK_PATH) -> bytes:
    try:
        with open(path, "rb") as fh:
            pcm = fh.read()
    except OSError:
        log.warning("wake_ack.pcm not found; wake acknowledgement falls back to beep")
        return WAKE_BEEP
    # Sanity: whole stereo PCM16 frames, 0.1-2 s. Anything else -> beep.
    if len(pcm) % 4 or not (48000 * 4 * 0.1 <= len(pcm) <= 48000 * 4 * 2):
        log.warning("wake_ack.pcm invalid size %d; falling back to beep", len(pcm))
        return WAKE_BEEP
    return pcm


WAKE_ACK = _load_wake_ack()


# ---------------------------------------------------------------- playback
class StreamingAudioSource(discord.AudioSource):
    """discord.py pulls 20 ms frames via read() from a thread."""

    MAX_BUFFERED_BYTES = DISCORD_FRAME_BYTES * 1500  # ~30 s, bounds RAM

    def __init__(self) -> None:
        self._chunks: collections.deque[bytes] = collections.deque()
        self._buffer = bytearray()
        self._queued_bytes = 0
        self._lock = threading.Lock()

    def feed(self, pcm_stereo_48k: bytes) -> None:
        with self._lock:
            self._chunks.append(pcm_stereo_48k)
            self._queued_bytes += len(pcm_stereo_48k)
            while self._queued_bytes > self.MAX_BUFFERED_BYTES and len(self._chunks) > 1:
                self._queued_bytes -= len(self._chunks.popleft())

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._buffer.clear()
            self._queued_bytes = 0

    @property
    def buffered_bytes(self) -> int:
        with self._lock:
            return len(self._buffer) + self._queued_bytes

    def read(self) -> bytes:
        with self._lock:
            while len(self._buffer) < DISCORD_FRAME_BYTES and self._chunks:
                chunk = self._chunks.popleft()
                self._queued_bytes -= len(chunk)
                self._buffer.extend(chunk)
            if len(self._buffer) >= DISCORD_FRAME_BYTES:
                frame = bytes(self._buffer[:DISCORD_FRAME_BYTES])
                del self._buffer[:DISCORD_FRAME_BYTES]
                return frame
            return b"\x00" * DISCORD_FRAME_BYTES

    def is_opus(self) -> bool:
        return False


# ------------------------------------------------------------------ receive
if voice_recv is not None:

    class MixerSink(voice_recv.AudioSink):
        """Collects per-user PCM; the audio loop mixes 20 ms frames.

        Buffers live in RAM only and are drained/discarded every 20 ms;
        nothing is recorded or stored."""

        def __init__(self) -> None:
            super().__init__()
            self.buffers: dict[int, bytearray] = {}
            self.lock = threading.Lock()

        def wants_opus(self) -> bool:
            return False  # decoded 48 kHz stereo PCM16

        def write(self, user, data) -> None:  # called from a receiver thread
            if user is None or getattr(user, "bot", False):
                return
            pcm = getattr(data, "pcm", b"") or b""
            if not pcm:
                return
            with self.lock:
                buf = self.buffers.setdefault(user.id, bytearray())
                buf.extend(pcm)
                cap = DISCORD_FRAME_BYTES * 100  # ~2 s per user, bounds latency
                if len(buf) > cap:
                    del buf[: len(buf) - cap]

        def pop_user_frames(self) -> dict:
            """One 20 ms frame per speaking user (unmixed, for wake KWS).

            Wake detection on the mixed frame dilutes the caller when
            friends talk over him; per-user streams (shared spotter model,
            one light stream each) keep his voice clean."""
            out = {}
            with self.lock:
                for user_id in [uid for uid, b in self.buffers.items() if not b]:
                    del self.buffers[user_id]
                for user_id, buf in self.buffers.items():
                    if len(buf) >= DISCORD_FRAME_BYTES:
                        out[user_id] = bytes(buf[:DISCORD_FRAME_BYTES])
                        del buf[:DISCORD_FRAME_BYTES]
                    elif buf:
                        out[user_id] = bytes(buf) + b"\x00" * (DISCORD_FRAME_BYTES - len(buf))
                        buf.clear()
            return out

        def backlog_frames(self) -> int:
            with self.lock:
                return max((len(b) // DISCORD_FRAME_BYTES for b in self.buffers.values()), default=0)

        def pop_mixed_frame(self) -> bytes:
            frames = []
            with self.lock:
                for user_id in [uid for uid, b in self.buffers.items() if not b]:
                    del self.buffers[user_id]
                for buf in self.buffers.values():
                    if len(buf) >= DISCORD_FRAME_BYTES:
                        frames.append(bytes(buf[:DISCORD_FRAME_BYTES]))
                        del buf[:DISCORD_FRAME_BYTES]
                    elif buf:
                        frames.append(bytes(buf) + b"\x00" * (DISCORD_FRAME_BYTES - len(buf)))
                        buf.clear()
            if not frames:
                return b"\x00" * DISCORD_FRAME_BYTES
            return mix_stereo_frames(frames)

        def cleanup(self) -> None:
            with self.lock:
                self.buffers.clear()

else:  # pragma: no cover
    MixerSink = None  # type: ignore


# ------------------------------------------------------------------- session
class GuildSession:
    """One guild: voice presence 24/7, backend session only when activated."""

    def __init__(self, guild_id: int) -> None:
        self.guild_id = guild_id
        self.voice: Optional[discord.VoiceClient] = None
        self.sink: Optional[MixerSink] = None
        self.source = StreamingAudioSource()
        self.session = None  # GeminiLiveSession | QwenLiveSession
        self.gate = QuotaGate()
        self.audio_task: Optional[asyncio.Task] = None
        self._session_lock = asyncio.Lock()
        self.started_at: Optional[float] = None
        self.last_speech_at: float = 0.0
        self.last_output_at: float = 0.0
        self.total_session_seconds: float = 0.0
        self.sessions_today: int = 0
        self._sessions_day: str = ""
        self.manual_leave = False
        self.desired_channel_id: Optional[int] = None
        self.notify_channel = None  # last text channel used for commands
        self.wake = create_wake_listener()  # template/status; per-user below
        self._wake_by_user: dict = {}
        self._wake_buffers: dict = {}
        self._transcript_buffer = ""
        self.current_model = GEMINI_LIVE_MODEL
        self.window = SessionWindow(
            max_session_s=MAX_SESSION_S, idle_close_s=SESSION_IDLE_CLOSE_S,
            turn_grace_s=TURN_GRACE_S, turn_idle_gate_s=TURN_IDLE_GATE_S,
        )
        if self.wake.available:
            log.info("Wake word listening enabled for guild %s: %s", guild_id, self.wake.detector.wake_words)
        else:
            log.info("Wake word unavailable for guild %s (%s); /ask only", guild_id, self.wake.reason)

    @property
    def active(self) -> bool:
        return self.session is not None and not self.session.closed.is_set()

    @property
    def in_voice(self) -> bool:
        return self.voice is not None and self.voice.is_connected()

    # ------------------------------------------------------------ voice I/O
    async def connect_to(self, channel) -> None:
        if voice_recv is None:
            raise RuntimeError("discord-ext-voice-recv غير مثبتة")
        self.manual_leave = False
        self.desired_channel_id = channel.id
        if self.in_voice:
            if self.voice.channel.id != channel.id:
                await self.voice.move_to(channel)
            self.gate.joined_voice()
            self._ensure_audio_loop()
            return
        # Clean up any stale disconnected client first.
        await self._teardown_voice()
        self.voice = await channel.connect(cls=voice_recv.VoiceRecvClient)
        self.sink = MixerSink()
        self.voice.listen(self.sink)
        self.gate.joined_voice()
        self.wake.reset()
        self._ensure_audio_loop()
        _state = getattr(self.voice, "_connection", None)
        log.info("Joined voice channel %s (guild %s), silent; "
                 "dave_protocol_version=%s %s pending_transitions=%s",
                 channel.id, self.guild_id,
                 getattr(_state, "dave_protocol_version", "?"),
                 _dave_session_diag(getattr(_state, "dave_session", None)),
                 getattr(_state, "dave_pending_transitions", "?"))

    async def _teardown_voice(self) -> None:
        if self.voice is not None:
            try:
                self.voice.stop_listening()
            except Exception:
                pass
            try:
                await self.voice.disconnect(force=True)
            except Exception:
                pass
            self.voice = None
            self.sink = None

    async def leave(self, manual: bool = True) -> None:
        if manual:
            self.manual_leave = True
        await self.stop_session("leave")
        self.gate.left_voice()
        if self.audio_task is not None:
            self.audio_task.cancel()
            try:
                await self.audio_task
            except (asyncio.CancelledError, Exception):
                pass
            self.audio_task = None
        await self._teardown_voice()

    def _ensure_audio_loop(self) -> None:
        if self.audio_task is None or self.audio_task.done():
            self.audio_task = asyncio.create_task(self._audio_loop())

    # ---------------------------------------------------------- backend I/O
    async def start_session(self, reason: str) -> bool:
        """Open a backend session. Caller must have passed the QuotaGate."""
        async with self._session_lock:
            if self.active:
                return True
            if VOICE_BACKEND == "gemini":
                api_key = env_or_none("GEMINI_API_KEY")
                if not api_key:
                    log.warning("GEMINI_API_KEY missing; cannot open session")
                    self.gate.open_failed()
                    return False
                # Legitimate model fallback within one project/key: if the
                # primary model refuses (e.g. 429), try the next free model.
                # No account/key rotation. Each attempt counts as a request.
                last_exc = None
                for model in (GEMINI_LIVE_MODEL, *GEMINI_FALLBACKS):
                    candidate = GeminiLiveSession(
                        api_key, on_audio=self._on_session_audio,
                        on_event=self._on_session_event, model=model,
                        voice=GEMINI_VOICE,
                    )
                    try:
                        await candidate.connect()
                    except Exception as exc:
                        last_exc = exc
                        log.warning("Gemini model %s connect failed (guild %s): %r",
                                    model, self.guild_id, exc)
                        await candidate.close()
                        self._count_session_today()
                        continue
                    self.session = candidate
                    self.current_model = model
                    break
                else:
                    log.warning("All Gemini models failed (guild %s): %r",
                                self.guild_id, last_exc)
                    self.session = None
                    self.gate.open_failed()
                    return False
            else:
                workspace_id = env_or_none("QWEN_WORKSPACE_ID")
                api_key = env_or_none("DASHSCOPE_API_KEY")
                if not workspace_id or not api_key:
                    log.warning("QWEN_WORKSPACE_ID/DASHSCOPE_API_KEY missing; cannot open session")
                    self.gate.open_failed()
                    return False
                self.session = QwenLiveSession(
                    workspace_id, api_key,
                    on_audio=self._on_session_audio,
                    on_event=self._on_session_event,
                )
            try:
                if VOICE_BACKEND != "gemini":
                    await self.session.connect()
            except Exception as exc:
                log.warning("%s connect failed (guild %s): %r", BACKEND_LABEL, self.guild_id, exc)
                await self.session.close()
                self.session = None
                self.gate.open_failed()
                return False
            self.started_at = time.monotonic()
            self.last_speech_at = self.started_at
            self.last_output_at = self.started_at
            self._transcript_buffer = ""
            self._count_session_today()
            if VOICE_BACKEND == "gemini":
                self.window.open(time.monotonic())
            if self.voice is not None and not self.voice.is_playing():
                self.voice.play(self.source)
            log.info("%s session opened (guild %s, via %s)", BACKEND_LABEL, self.guild_id, reason)
            return True

    def _count_session_today(self) -> None:
        """Gemini free RPD resets midnight Pacific; count sessions per PT day."""
        try:
            from zoneinfo import ZoneInfo
            import datetime
            day = datetime.datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
        except Exception:
            day = time.strftime("%Y-%m-%d", time.gmtime())
        if day != self._sessions_day:
            self._sessions_day = day
            self.sessions_today = 0
        self.sessions_today += 1

    async def stop_session(self, reason: str = "manual") -> None:
        """Close the backend session NOW (stops usage), back to silent listening."""
        async with self._session_lock:
            self.source.clear()  # stop playback immediately, even mid-sentence
            if self.session is not None:
                if self.started_at:
                    self.total_session_seconds += time.monotonic() - self.started_at
                await self.session.close()
                self.session = None
                self.started_at = None
                log.info("%s session closed (guild %s, reason %s); silent, zero usage",
                         BACKEND_LABEL, self.guild_id, reason)
            if self.gate.session_open:
                self.gate.session_ended()
            self._transcript_buffer = ""
            self.window.close()
            self.wake.reset()

    async def activate(self, reason: str) -> bool:
        """Gate-checked activation via /ask or wake word.

        Gemini: if the 30-min window is already open, reuse the same
        session and just start a new gated turn (no new daily request)."""
        if VOICE_BACKEND == "gemini" and self.active and self.window.is_open:
            self.window.begin_turn(time.monotonic())
            self._transcript_buffer = ""
            if reason == "wake":
                self.source.feed(WAKE_ACK)  # «إيه، معك»
            log.info("Gemini turn %d started in existing window (guild %s, via %s)",
                     self.window.turns, self.guild_id, reason)
            return True
        action = self.gate.ask_command() if reason == "ask" else self.gate.wake_word_heard()
        if action is not Action.OPEN_SESSION:
            return self.active
        ok = await self.start_session(reason)
        if ok and reason == "wake":
            self.source.feed(WAKE_ACK)  # «إيه، معك» spoken ack
        return ok

    async def hush(self, reason: str = "hush") -> bool:
        was_active = self.active
        if self.gate.hush() is Action.CLOSE_SESSION or was_active:
            await self.stop_session(reason)
        else:
            self.source.clear()
        return was_active

    async def _on_session_audio(self, pcm_24k_mono: bytes) -> None:
        self.last_output_at = time.monotonic()
        if VOICE_BACKEND == "gemini":
            self.window.note_output(self.last_output_at)
        self.source.feed(qwen_output_to_discord(pcm_24k_mono))

    async def _on_session_event(self, event: dict) -> None:
        """Spoken «اسكت» hushes immediately; Gemini interruption clears playback."""
        if event.get("type") == "interrupted":
            self.source.clear()
            return
        if event.get("type") == "turn_complete":
            if VOICE_BACKEND == "gemini":
                self.window.note_turn_complete(time.monotonic())
            return
        if event.get("type") == "session_resumed":
            # Resumption reconnect may count as another free-tier request.
            self._count_session_today()
            log.info("Gemini session resumed; counting as request (guild %s)", self.guild_id)
            return
        if event.get("type") == "go_away":
            log.info("Gemini GoAway (guild %s, timeLeft=%s); resumption will reconnect",
                     self.guild_id, event.get("timeLeft"))
            return
        text = event.get("text", "") if event.get("type") == "input_transcript" else qwen_input_transcript(event)
        if not text:
            return
        self._transcript_buffer = (self._transcript_buffer + " " + text)[-200:]
        if contains_phrase(self._transcript_buffer, DEFAULT_HUSH_PHRASES):
            log.info("Spoken hush heard (guild %s)", self.guild_id)
            asyncio.create_task(self.hush("spoken-hush"))

    # ------------------------------------------------------------ audio loop
    def _wake_for(self, user_id):
        """Per-user wake listener (shared model, own stream+AGC+segment).

        Capped at 4 concurrent speakers to bound CPU on Render Free;
        least-recently-created listener is evicted beyond that."""
        listener = self._wake_by_user.get(user_id)
        if listener is None:
            if len(self._wake_by_user) >= 4:
                oldest = next(iter(self._wake_by_user))
                del self._wake_by_user[oldest]
                self._wake_buffers.pop(oldest, None)
            listener = create_wake_listener()
            self._wake_by_user[user_id] = listener
        return listener

    async def _feed_wake(self, frame: bytes, user_id=None) -> None:
        """Local-only wake spotting, ~50 ms chunks. Never transmitted."""
        if not self.wake.available:
            return
        listener = self._wake_for(user_id)
        buf = self._wake_buffers.setdefault(user_id, bytearray())
        buf.extend(discord_frame_to_qwen(frame))
        if len(buf) > 32000:  # ~1 s cap if the executor stalls
            del buf[: len(buf) - 32000]
        if len(buf) >= 1600:  # 50 ms at 16 kHz mono PCM16
            chunk = bytes(buf)
            buf.clear()
            heard = await asyncio.get_running_loop().run_in_executor(
                None, listener.feed_pcm16k, chunk
            )
            if heard:
                log.info("Wake word heard (guild %s, user %s)", self.guild_id, user_id)
                await self.activate("wake")

    async def _feed_wake_silence(self) -> None:
        """Feed silence only to listeners mid-segment so VAD replay can
        close the segment (Discord sends no frames while nobody speaks);
        idle listeners cost no CPU."""
        for uid, listener in list(self._wake_by_user.items()):
            if getattr(listener, "_seg", None):
                await self._feed_wake(b"\x00" * DISCORD_FRAME_BYTES, uid)

    async def _audio_loop(self) -> None:
        """Every 20 ms while in voice.

        Silent (no session): frames go ONLY to local wake spotting.
        Gemini window open, between turns: same local-only gating — room
        conversation is NOT streamed to Gemini and it cannot interject.
        Gemini turn active / Qwen active: frames stream to the backend.
        """
        speech_run_ms = 0.0
        try:
            while self.in_voice:
                user_frames = self.sink.pop_user_frames() if self.sink else {}
                frame = (mix_stereo_frames(list(user_frames.values()))
                         if user_frames else b"\x00" * DISCORD_FRAME_BYTES)
                now = time.monotonic()
                if self.session is not None and self.session.closed.is_set():
                    await self.stop_session("backend-closed")
                if self.active and VOICE_BACKEND == "gemini":
                    reason = self.window.expired_reason(now)
                    if reason:
                        await self.stop_session(reason)
                    elif self.window.should_send_audio(now):
                        level = rms(frame)
                        if level >= SPEECH_RMS_THRESHOLD:
                            self.last_speech_at = now
                            self.window.note_speech(now)
                            speech_run_ms += 20
                            if speech_run_ms >= BARGE_IN_MS and self.source.buffered_bytes > DISCORD_FRAME_BYTES * 5:
                                self.source.clear()
                                speech_run_ms = 0.0
                        else:
                            speech_run_ms = 0.0
                        try:
                            await self.session.send_audio(discord_frame_to_qwen(frame))
                        except Exception as exc:
                            log.warning("Gemini send failed (guild %s): %r", self.guild_id, exc)
                            await self.stop_session("send-error")
                    else:
                        # Gated: session window open but not asked — local only.
                        speech_run_ms = 0.0
                        for uid, uframe in user_frames.items():
                            await self._feed_wake(uframe, uid)
                        if not user_frames:
                            await self._feed_wake_silence()
                elif self.active:  # Qwen: unchanged behaviour
                    level = rms(frame)
                    if level >= SPEECH_RMS_THRESHOLD:
                        self.last_speech_at = now
                        speech_run_ms += 20
                        if speech_run_ms >= BARGE_IN_MS and self.source.buffered_bytes > DISCORD_FRAME_BYTES * 5:
                            self.source.clear()
                            speech_run_ms = 0.0
                    else:
                        speech_run_ms = 0.0
                    try:
                        await self.session.send_audio(discord_frame_to_qwen(frame))
                    except Exception as exc:
                        log.warning("%s send failed (guild %s): %r", BACKEND_LABEL, self.guild_id, exc)
                        await self.stop_session("send-error")
                    if self.active and now - self.last_speech_at > IDLE_TIMEOUT_S \
                            and now - self.last_output_at > IDLE_TIMEOUT_S:
                        await self.stop_session(f"idle>{IDLE_TIMEOUT_S:.0f}s")
                    elif self.active and self.started_at and now - self.started_at > MAX_SESSION_S:
                        await self.stop_session(f"max>{MAX_SESSION_S:.0f}s")
                else:
                    for uid, uframe in user_frames.items():
                        await self._feed_wake(uframe, uid)
                    if not user_frames:
                        await self._feed_wake_silence()
                # Drain backlog (executor/KWS slower than realtime on
                # 0.1 CPU) instead of sleeping and letting the sink cap
                # truncate the start of the wake phrase.
                if not (self.sink and self.sink.backlog_frames() > 2):
                    await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("audio loop stopped for guild %s: %r", self.guild_id, exc)
        finally:
            if self.active:
                await self.stop_session("audio-loop-ended")
            if self.gate.state is not BotState.OUT_OF_VOICE and not self.in_voice:
                self.gate.left_voice()

    def _wake_status_line(self) -> str:
        if not self.wake.available:
            return f"كلمة التنبيه: غير مفعّلة ({self.wake.reason})"
        listeners = list(self._wake_by_user.values()) or [self.wake]
        st = {
            "seconds_fed": sum(getattr(l, "stats", {}).get("seconds_fed", 0) for l in listeners),
            "triggers": sum(getattr(l, "stats", {}).get("triggers", 0) for l in listeners),
            "replay_checks": sum(getattr(l, "stats", {}).get("replay_checks", 0) for l in listeners),
            "gain": max((getattr(l, "stats", {}).get("gain", 1.0) for l in listeners), default=1.0),
            "last_trigger_at": max((getattr(l, "stats", {}).get("last_trigger_at") or 0 for l in listeners), default=0) or None,
            "last_keyword": next((l.stats["last_keyword"] for l in listeners if getattr(l, "stats", {}).get("last_keyword")), ""),
        }
        last = st.get("last_trigger_at")
        ago = f"قبل {time.monotonic() - last:.0f}ث" if last else "ما تنبّهت بعد"
        return (
            f"كلمة التنبيه: سمعت {st.get('seconds_fed', 0):.0f}ث صوت محليًا، "
            f"تنبّهت {st.get('triggers', 0)} مرة (آخرها {ago}"
            + (f": {st['last_keyword']}" if st.get("last_keyword") else "")
            + f")، تضخيم الصوت ×{st.get('gain', 1.0):.1f}"
        )

    def status_text(self) -> str:
        lines = [f"بالروم: {'إيه' if self.in_voice else 'لا'}",
                 "استقبال الصوت (DAVE): فك ناجح {dave_ok}، passthrough ناجح {passthrough_ok}، فشل {dave_fail}، "
                 "ssrc مجهول {unknown_ssrc}، حزم تالفة تخطيتها {opus_skip}".format(
                     **VOICE_RECV_STATS),
                 "DAVE session: " + _dave_session_diag(
                     getattr(getattr(self.voice, "_connection", None),
                             "dave_session", None)),
                 self._wake_status_line()]
        if self.active and self.started_at and VOICE_BACKEND == "gemini":
            now = time.monotonic()
            remaining = self.window.remaining_s(now)
            state_ar = "أسمعك الحين (دور نشط)" if self.window.turn_active else \
                "النافذة مفتوحة بس البوابة مسكرة — كلام الروم ما يروح لـ Gemini، نادني «يا عماد»"
            lines.append(
                f"نافذة جلسة Gemini مفتوحة: باقي {remaining / 60:.1f} من {MAX_SESSION_S / 60:.0f} دقيقة، "
                f"أسئلة هذي الجلسة: {self.window.turns}. {state_ar}. "
                f"تسكر بعد {SESSION_IDLE_CLOSE_S / 60:.0f} دقائق بدون سؤال أو قول «اسكت»"
            )
        elif self.active and self.started_at:
            elapsed = time.monotonic() - self.started_at
            lines.append(
                f"جلسة {BACKEND_LABEL} شغالة من {elapsed:.0f} ثانية "
                f"(تسكر بعد {IDLE_TIMEOUT_S:.0f}ث صمت أو {MAX_SESSION_S / 60:.0f} دقائق، أو قول «اسكت»)"
            )
        elif self.in_voice:
            if self.wake.available:
                words = " / ".join(self.wake.detector.wake_words[:2])
                lines.append(f"ساكت وأسمع كلمة التنبيه محليًا ({words}) — صفر استهلاك من الحصة")
            else:
                lines.append(f"ساكت (صفر استهلاك) — التنبيه الصوتي غير مفعّل: {self.wake.reason}؛ استخدم /ask")
        else:
            lines.append("برا الروم، والجلسة مسكرة (صفر استهلاك)")
        total = self.total_session_seconds + (
            time.monotonic() - self.started_at if self.active and self.started_at else 0.0
        )
        if VOICE_BACKEND == "gemini":
            lines.append(
                f"الموديل: {self.current_model} (مجاني، بديل: {', '.join(GEMINI_FALLBACKS) or 'لا يوجد'}) — طلبات/جلسات اليوم: {self.sessions_today} "
                f"(الموديل الأساسي حدّه المنشور {FREE_TPM:,} توكن/دقيقة بدون حد يومي منشور؛ "
                f"البديل gemini-live-1 حدّه {FREE_RPD}/يوم و{FREE_RPM}/دقيقة. "
                "الأرقام الفعلية في AI Studio). مجموع زمن النوافذ: "
                f"{total / 60:.1f} دقيقة من تشغيل البوت"
            )
        else:
            lines.append(
                f"مجموع جلسات Qwen من تشغيل البوت: {total / 60:.1f} دقيقة "
                f"(≈{quota_used_percent(total):.2f}% من الحصة المجانية 10 ساعات)"
            )
        return "\n".join(lines)


# ----------------------------------------------------------------------- bot
intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

bot = commands.Bot(command_prefix="!", intents=intents)
sessions: dict[int, GuildSession] = {}
_supervisor_task: Optional[asyncio.Task] = None


def get_session(guild_id: int) -> GuildSession:
    return sessions.setdefault(guild_id, GuildSession(guild_id))


# Essam renamed the bot «عماد» (2027-01-01); the per-guild nickname is
# what members see in the server, so display "عماد" there. (Account
# username is changed separately in the Discord Developer Portal.)
GUILD_NICKNAME = "عماد"


async def ensure_guild_nickname(guild) -> None:
    """Set the bot's nickname in ``guild`` to "عماد" if it differs.

    Best-effort only: a missing member object or missing Manage Nicknames
    permission must never break joining/ready handling.
    """
    try:
        me = getattr(guild, "me", None)
        if me is None or getattr(me, "nick", None) == GUILD_NICKNAME:
            return
        await me.edit(nick=GUILD_NICKNAME)
        log.info("Set guild nickname to %r (guild %s)",
                 GUILD_NICKNAME, getattr(guild, "id", "?"))
    except Exception as exc:
        log.warning("Could not set guild nickname to %r (guild %s): %r",
                    GUILD_NICKNAME, getattr(guild, "id", "?"), exc)


async def do_join(ctx) -> str:
    if voice_recv is None:
        return "مكتبة استقبال الصوت discord-ext-voice-recv غير مثبتة. ثبّت requirements.txt أول."
    session = get_session(ctx.guild.id)
    session.notify_channel = getattr(ctx, "channel", None)
    author = getattr(ctx, "author", None) or getattr(ctx, "user", None)
    author_voice = getattr(author, "voice", None)
    if author_voice is None or author_voice.channel is None:
        return "ادخل روم صوتي أول، بعدين اكتب /join"
    try:
        await session.connect_to(author_voice.channel)
    except Exception as exc:
        return f"ما قدرت أدخل الروم: {exc!r}"
    await ensure_guild_nickname(ctx.guild)
    wake_note = "نادني «يا عماد»" if session.wake.available else "اكتب /ask"
    return f"أنا معكم بالروم وساكت تمامًا (صفر استهلاك). {wake_note} إذا تبغاني أرد، وقول «اسكت» أو /hush عشان أسكت."


async def do_leave(ctx) -> str:
    session = get_session(ctx.guild.id)
    await session.leave(manual=True)
    return f"طلعت من الروم وسكّرت جلسة {BACKEND_LABEL}. الرجوع التلقائي موقوف لين تكتب /join أو يعاد تشغيل البوت."


async def do_ask(ctx) -> str:
    session = get_session(ctx.guild.id)
    session.notify_channel = getattr(ctx, "channel", None)
    if not session.in_voice:
        joined = await do_join(ctx)
        if not session.in_voice:
            return joined
    if session.active and VOICE_BACKEND == "gemini":
        await session.activate("ask")
        return ("نفس الجلسة مفتوحة أصلًا، أسمعك الحين بدون جلسة جديدة 🎙️ "
                f"باقي {session.window.remaining_s(time.monotonic()) / 60:.0f} دقيقة تقريبًا. "
                "قول «اسكت» أو /hush يسكّر النافذة كلها.")
    if session.active:
        return "الجلسة شغالة أصلًا، اسأل على طول. قول «اسكت» أو /hush يسكّرها."
    if VOICE_BACKEND == "gemini" and not env_or_none("GEMINI_API_KEY"):
        return "ناقص GEMINI_API_KEY في متغيرات البيئة (شوف README: مفتاح مجاني من AI Studio)."
    if VOICE_BACKEND == "qwen" and (not env_or_none("QWEN_WORKSPACE_ID") or not env_or_none("DASHSCOPE_API_KEY")):
        return "ناقص QWEN_WORKSPACE_ID أو DASHSCOPE_API_KEY في متغيرات البيئة (شوف README)."
    if not await session.activate("ask"):
        return f"ما قدرت أفتح جلسة {BACKEND_LABEL}. شيّك المفتاح وحدود الخطة المجانية."
    if VOICE_BACKEND == "gemini":
        return (
            "أسمعك الحين 🎙️ اسأل، وبعد جوابي تقدر تناديني «يا عماد» لأسئلة ثانية "
            f"بنفس الجلسة لين {MAX_SESSION_S / 60:.0f} دقيقة. بين الأسئلة كلام الروم ما يروح لـ Gemini. "
            "قول «اسكت» أو /hush يسكّر النافذة."
        )
    return (
        "أسمعك الحين 🎙️ اسأل سؤالك. "
        f"بتسكر الجلسة بعد {IDLE_TIMEOUT_S:.0f} ثانية صمت، أو قول «اسكت»."
    )


async def do_hush(ctx) -> str:
    session = get_session(ctx.guild.id)
    was_active = await session.hush("hush-command")
    return "سكّرت الجلسة وسكتّ ✅ ما عاد يستهلك من الحصة، وأسمع كلمة «عماد» بس (و«محمود»/«جيميناي» القديمة تشتغل بعد)." \
        if was_active else "أنا ساكت أصلًا والجلسة مسكرة (صفر استهلاك)."


async def do_status(ctx) -> str:
    return get_session(ctx.guild.id).status_text()


# ------------------------------------------------------------- auto-rejoin
def pick_auto_voice_channel(guilds):
    """Pick (guild, channel) to auto-join when no env IDs are configured.

    First guild that has voice channels wins; within it prefer a channel
    named "Lobby" (case-insensitive), else the first channel with members,
    else the first voice channel. Returns None if no guild has one.
    """
    for guild in guilds or []:
        channels = list(getattr(guild, "voice_channels", None) or [])
        if not channels:
            continue
        for channel in channels:
            if str(getattr(channel, "name", "")).strip().lower() == "lobby":
                return guild, channel
        for channel in channels:
            if getattr(channel, "members", None):
                return guild, channel
        return guild, channels[0]
    return None


async def _supervisor() -> None:
    """24/7 presence: keep the bot in a voice channel, silent.

    Target is the configured DISCORD_GUILD_ID/DISCORD_VOICE_CHANNEL_ID
    channel when both are set; otherwise auto-discovered via
    pick_auto_voice_channel (Lobby first) so no env IDs are needed.
    Rejoins after disconnects/restarts with exponential backoff. A manual
    /leave pauses this until /join or restart (session.manual_leave).
    Never opens a backend session.
    """
    configured = bool(CONFIG_GUILD_ID and CONFIG_VOICE_CHANNEL_ID)
    if not configured:
        log.info("Auto-join: no DISCORD_GUILD_ID/DISCORD_VOICE_CHANNEL_ID; "
                 "will join Lobby / first busy / first voice channel")
    attempt = 0
    while True:
        try:
            if configured:
                guild = bot.get_guild(CONFIG_GUILD_ID)
                channel = guild.get_channel(CONFIG_VOICE_CHANNEL_ID) if guild else None
                if channel is None:
                    log.warning("Configured voice channel %s not found; retrying",
                                CONFIG_VOICE_CHANNEL_ID)
                    await asyncio.sleep(backoff_delay(attempt))
                    attempt += 1
                    continue
            else:
                picked = pick_auto_voice_channel(bot.guilds)
                if picked is None:
                    log.warning("Auto-join: no voice channel found yet; retrying")
                    await asyncio.sleep(backoff_delay(attempt))
                    attempt += 1
                    continue
                guild, channel = picked
            session = get_session(guild.id)
            if session.manual_leave or session.in_voice:
                attempt = 0
                await asyncio.sleep(5)
                continue
            if CONFIG_TEXT_CHANNEL_ID and session.notify_channel is None:
                session.notify_channel = guild.get_channel(CONFIG_TEXT_CHANNEL_ID)
            await session.connect_to(channel)
            attempt = 0
            log.info("Auto-joined voice channel %s (%r, guild %s, silent)",
                     channel.id, getattr(channel, "name", "?"), guild.id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            delay = backoff_delay(attempt)
            log.warning("Auto-rejoin failed (%r); retry in %.0fs", exc, delay)
            attempt += 1
            await asyncio.sleep(delay)
            continue
        await asyncio.sleep(5)


@bot.event
async def on_voice_state_update(member, before, after) -> None:
    """If the bot itself gets disconnected/moved out, close the session at once;
    the supervisor will bring it back (silent) unless /leave was used."""
    if bot.user is None or member.id != bot.user.id:
        return
    session = get_session(member.guild.id)
    if before.channel is not None and after.channel is None:
        if session.active:
            await session.stop_session("disconnected")
        session.gate.left_voice()
        log.info("Bot disconnected from voice (guild %s)", member.guild.id)


# Slash commands -------------------------------------------------------------
@bot.tree.command(name="join", description="يدخل عماد رومك الصوتي ويسكت")
async def slash_join(interaction: discord.Interaction) -> None:
    await interaction.response.defer()
    await interaction.followup.send(await do_join(interaction))


@bot.tree.command(name="leave", description="يطلع عماد من الروم ويسكر الجلسة")
async def slash_leave(interaction: discord.Interaction) -> None:
    await interaction.response.defer()
    await interaction.followup.send(await do_leave(interaction))


@bot.tree.command(name="ask", description="يفتح الجلسة ويسمع سؤالك")
async def slash_ask(interaction: discord.Interaction) -> None:
    await interaction.response.defer()
    await interaction.followup.send(await do_ask(interaction))


@bot.tree.command(name="hush", description="يسكر الجلسة فورًا ويسكت")
async def slash_hush(interaction: discord.Interaction) -> None:
    await interaction.response.defer()
    await interaction.followup.send(await do_hush(interaction))


@bot.tree.command(name="status", description="حالة عماد واستهلاك الجلسات")
async def slash_status(interaction: discord.Interaction) -> None:
    await interaction.response.send_message(await do_status(interaction))


# Text commands (!join ...) ---------------------------------------------------
@bot.command(name="join")
async def text_join(ctx: commands.Context) -> None:
    await ctx.send(await do_join(ctx))


@bot.command(name="leave")
async def text_leave(ctx: commands.Context) -> None:
    await ctx.send(await do_leave(ctx))


@bot.command(name="ask")
async def text_ask(ctx: commands.Context) -> None:
    await ctx.send(await do_ask(ctx))


@bot.command(name="hush")
async def text_hush(ctx: commands.Context) -> None:
    await ctx.send(await do_hush(ctx))


@bot.command(name="status")
async def text_status(ctx: commands.Context) -> None:
    await ctx.send(await do_status(ctx))


@bot.event
async def on_guild_join(guild) -> None:
    await ensure_guild_nickname(guild)


@bot.event
async def on_ready() -> None:
    global _supervisor_task
    for guild in bot.guilds:
        await ensure_guild_nickname(guild)
    try:
        await bot.tree.sync()
    except Exception as exc:
        log.warning("slash sync failed: %s", exc)
    if _supervisor_task is None or _supervisor_task.done():
        _supervisor_task = asyncio.create_task(_supervisor())
    log.info("Logged in as %s (backend=%s, voice_recv=%s)", bot.user, VOICE_BACKEND, voice_recv is not None)


def _health_server() -> None:
    port = int(os.environ.get("PORT", "0") or 0)
    if not port:
        return
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"imad ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main() -> None:
    import threading
    threading.Thread(target=_health_server, daemon=True).start()
    token = env_or_none("DISCORD_TOKEN")
    if not token:
        raise SystemExit("DISCORD_TOKEN غير موجود في متغيرات البيئة (شوف README و .env.example)")
    bot.run(token)


if __name__ == "__main__":
    main()
