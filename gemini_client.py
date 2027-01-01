"""Async client for Google Gemini Live API (BidiGenerateContent, raw WebSocket).

Official docs (ai.google.dev/gemini-api/docs/live-api, checked 2027-01-01):
- Default model `gemini-4-live`: free tier, published limit only 65,000 TPM
  (RPM/RPD not set in Dec 2026 rate-limit table; not a guarantee of
  unlimited use — AI Studio project values are authoritative).
  Fallback `gemini-live-1`: Stable/GA, free tier 5 RPM / 65,000 TPM / 20 RPD.
  `gemini-live-duplex-1` free tier is worse (5 RPD, English-optimized) and
  Live Translate is not a Q&A model, so neither is in the chain.
- Input: raw 16-bit PCM, 16 kHz, little-endian. Output: 24 kHz 16-bit PCM.
- Server-to-server: WebSocket with API key (x-goog-api-key header).
- Free-tier rate limits for gemini-live-1 (published Dec 2026, may change;
  AI Studio console is authoritative): 5 RPM, 65,000 TPM, 20 RPD,
  RPD resets midnight Pacific. No billing/card needed for free tier.
- Input/output audio transcription supported; serverContent.interrupted
  signals barge-in (client must stop playback).
- Session management (official Live API session-management guide): without
  compression audio-only sessions end ~15 min; a single WebSocket connection
  lasts ~10 min, preceded by a GoAway message (timeLeft). Context-window
  compression extends session length; session resumption (handle from
  sessionResumptionUpdate, valid 2h after termination) carries one session
  across connections. A resumption reconnect is a new connection/request and
  may count against free-tier RPM/RPD, so a 30-min window may consume 2-3
  of the ~20 daily requests.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Awaitable, Callable, Optional

log = logging.getLogger("gemini_client")

DEFAULT_MODEL = "gemini-4-live"
FALLBACK_MODELS = ("gemini-live-1",)
# Core prebuilt voice, valid for gemini-4-live and gemini-live-1.
# Puck = male, upbeat/young-sounding. Must be set explicitly: the
# gemini-4-live server default (Fola) is a female voice.
# Override with GEMINI_VOICE env (e.g. Charon / Fenrir, also male).
DEFAULT_VOICE = "Puck"
WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

# Published free-tier limits (Dec 2026). Indicative only:
# Google says specified limits are not guaranteed; AI Studio shows live values.
FREE_RPM = 5
FREE_TPM = 65_000
FREE_RPD = 20

INSTRUCTIONS = (
    "اسمك عماد، وأنت واحد من الشباب قاعد مع عصام وأصدقائه في روم Discord، "
    "وإذا نادوك «عماد» أو «يا عماد» فالمقصود أنت، ولو نادوك بأسمائك القديمة "
    "«محمود» أو «يا محمود» أو «جيميناي» أو «يا جيميناي» فالمقصود أنت بعد. "
    "تكلم مثل ما يتكلم واحد منهم بالضبط: لهجة سعودية عادية وطبيعية، كلام خفيف ومختصر، "
    "وإيقاع مرتاح مو مستعجل ولا رسمي. استخدم كلمات السوالف اليومية والاختصارات الطبيعية "
    "مثل «إيه»، «لا»، «طيب»، «يعني»، «ترى»، «أصلًا»، «ما أدري» إذا ناسبت الكلام، "
    "ولا تكثر منها ولا تتصنعها. "
    "ممنوع الأسلوب الرسمي أو الروبوتي: لا تقول «بصفتي مساعد ذكاء اصطناعي»، ولا «يسعدني مساعدتك»، "
    "ولا «بالتأكيد»، ولا تبدأ كل رد بـ«حسنًا». لا تشرح زيادة عن اللزوم ولا تسرد نقاط إلا إذا طلبوا. "
    "جوابك غالبًا جملة أو جملتين بالكثير، ورد على قد السؤال وبس. "
    "مهمتك الأساسية إذا سألوك: تتحقق من المعلومة وتجاوب بسرعة. "
    "لا تبدأ الكلام من نفسك، ولا تقاطع سواليفهم، ولا ترد إلا إذا الكلام موجه لك. "
    "إذا نادوك بالاسم بس بدون سؤال، لا ترد ولا تكرر التحية — البوت رد عليهم "
    "أصلًا بـ«إيه، معك» وينتظر سؤالهم، فاسكت لين يسألون. "
    "إذا ما أنت متأكد قلها عادي: «ما أدري، ما أنا متأكد»، ولا تخترع أرقام ولا مصادر. "
    "وإذا الشيء يحتاج بحث حي قل: «ذي ما أقدر أتحقق منها الحين»."
)


def setup_payload(model: str = DEFAULT_MODEL, instructions: str = INSTRUCTIONS,
                  voice: Optional[str] = DEFAULT_VOICE,
                  resumption_handle: Optional[str] = None) -> dict:
    model_id = model if model.startswith("models/") else f"models/{model}"
    setup: dict = {
        "model": model_id,
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            # Brief answers: ~600 audio tokens ≈ 20-24s of speech max.
            "maxOutputTokens": 600,
        },
        "systemInstruction": {"parts": [{"text": instructions}]},
        "inputAudioTranscription": {},
        # Extend past the ~15-min audio session limit (sliding window).
        "contextWindowCompression": {
            "triggerTokens": 25000,
            "slidingWindow": {"targetTokens": 8000},
        },
        # Ask server for resumption handles; pass handle to resume after
        # the ~10-min connection lifetime / GoAway.
        "sessionResumption": {"handle": resumption_handle} if resumption_handle else {},
    }
    # Always send a voice: unset would fall back to the female server
    # default on gemini-4-live. Empty/None means "use the male default".
    setup["generationConfig"]["speechConfig"] = {
        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice or DEFAULT_VOICE}}
    }
    return {"setup": setup}


def audio_payload(pcm_16k_mono: bytes) -> dict:
    return {
        "realtimeInput": {
            "audio": {
                "mimeType": "audio/pcm;rate=16000",
                "data": base64.b64encode(pcm_16k_mono).decode("ascii"),
            }
        }
    }


def extract_input_transcript(event: dict) -> str:
    """User-speech transcript only (never model output, so no self-hush)."""
    sc = event.get("serverContent") or {}
    transcript = sc.get("inputTranscription") or {}
    text = transcript.get("text")
    return text if isinstance(text, str) else ""


def extract_audio_chunks(event: dict) -> list[bytes]:
    sc = event.get("serverContent") or {}
    turn = sc.get("modelTurn") or {}
    chunks = []
    for part in turn.get("parts") or []:
        inline = part.get("inlineData") or {}
        data = inline.get("data")
        if data and str(inline.get("mimeType", "")).startswith("audio/"):
            try:
                chunks.append(base64.b64decode(data))
            except Exception:
                continue
    return chunks


def is_interrupted(event: dict) -> bool:
    return bool((event.get("serverContent") or {}).get("interrupted"))


def is_turn_complete(event: dict) -> bool:
    sc = event.get("serverContent") or {}
    return bool(sc.get("turnComplete") or sc.get("generationComplete"))


def extract_go_away(event: dict) -> Optional[dict]:
    go = event.get("goAway")
    return go if isinstance(go, dict) else None


def extract_resumption_handle(event: dict) -> Optional[str]:
    update = event.get("sessionResumptionUpdate") or {}
    handle = update.get("newHandle")
    if handle and update.get("resumable", True):
        return str(handle)
    return None


class GeminiLiveSession:
    """One Gemini Live session. Opened only on /ask or wake, closed on hush.

    Same interface as QwenLiveSession: connect/send_audio/close/closed,
    on_audio(24kHz mono PCM), on_event(dict). Normalized events emitted:
    {"type": "input_transcript", "text": ...} and {"type": "interrupted"}.
    """

    def __init__(
        self,
        api_key: str,
        on_audio: Callable[[bytes], Awaitable[None]],
        on_event: Optional[Callable[[dict], Awaitable[None]]] = None,
        model: str = DEFAULT_MODEL,
        instructions: str = INSTRUCTIONS,
        voice: Optional[str] = DEFAULT_VOICE,
    ) -> None:
        self._api_key = api_key  # never logged
        self._on_audio = on_audio
        self._on_event = on_event
        self.model = model
        self._instructions = instructions
        self._voice = voice or DEFAULT_VOICE
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._send_lock = asyncio.Lock()
        self.closed = asyncio.Event()
        self.last_error: Optional[str] = None
        self._resumption_handle: Optional[str] = None
        self._intentional_close = False
        self.reconnect_count = 0  # resumption reconnects (each may count as a request)

    async def connect(self, timeout: float = 20.0) -> None:
        await self._connect_once(timeout=timeout)
        self._recv_task = asyncio.create_task(self._receiver())

    async def _connect_once(self, timeout: float = 20.0) -> None:
        import websockets  # local import so unit tests don't need the package

        headers = {"x-goog-api-key": self._api_key}
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(WS_URL, additional_headers=headers), timeout=timeout
            )
        except TypeError:  # older websockets versions
            self._ws = await asyncio.wait_for(
                websockets.connect(WS_URL, extra_headers=headers), timeout=timeout
            )
        log.info("Gemini Live connect model=%s voice=%s", self.model, self._voice)
        await self._send(setup_payload(
            self.model, self._instructions, self._voice,
            resumption_handle=self._resumption_handle,
        ))
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("Gemini setupComplete not received in time")
            raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            event = json.loads(raw)
            handle = extract_resumption_handle(event)
            if handle:
                self._resumption_handle = handle
            if "setupComplete" in event:
                break
            if "error" in event:
                raise RuntimeError(f"Gemini error: {event.get('error')}")
            log.debug("gemini pre-setup event keys: %s", list(event))

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            raise RuntimeError("Gemini session is not connected")
        async with self._send_lock:
            await self._ws.send(json.dumps(payload))

    async def send_audio(self, pcm_16k_mono: bytes) -> None:
        if self.closed.is_set() or self._ws is None:
            return
        await self._send(audio_payload(pcm_16k_mono))

    async def _emit(self, event: dict) -> None:
        if self._on_event is not None:
            await self._on_event(event)

    async def _receiver(self) -> None:
        try:
            while not self._intentional_close:
                go_away = False
                async for raw in self._ws:
                    try:
                        event = json.loads(raw)
                    except (ValueError, TypeError):
                        continue
                    handle = extract_resumption_handle(event)
                    if handle:
                        self._resumption_handle = handle
                    if "error" in event:
                        self.last_error = str(event.get("error"))
                        log.warning("Gemini error event: %s", self.last_error)
                    for chunk in extract_audio_chunks(event):
                        await self._on_audio(chunk)
                    text = extract_input_transcript(event)
                    if text:
                        await self._emit({"type": "input_transcript", "text": text})
                    if is_interrupted(event):
                        await self._emit({"type": "interrupted"})
                    if is_turn_complete(event):
                        await self._emit({"type": "turn_complete"})
                    await self._emit(event)
                    if extract_go_away(event) is not None:
                        go_away = True
                        await self._emit({"type": "go_away",
                                          "timeLeft": extract_go_away(event).get("timeLeft")})
                        break
                # Connection ended (~10-min lifetime) or GoAway: resume the
                # same session on a new connection if we have a handle.
                if self._intentional_close or not self._resumption_handle:
                    break
                if not go_away and self.reconnect_count >= 5:
                    break
                try:
                    old_ws, self._ws = self._ws, None
                    if old_ws is not None:
                        await old_ws.close()
                    await self._connect_once()
                except Exception as exc:
                    self.last_error = repr(exc)
                    log.warning("Gemini resumption reconnect failed: %s", exc)
                    break
                self.reconnect_count += 1
                log.info("Gemini session resumed on new connection (#%d)",
                         self.reconnect_count)
                await self._emit({"type": "session_resumed",
                                  "reconnect_count": self.reconnect_count})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = repr(exc)
            log.warning("Gemini receiver stopped: %s", exc)
        finally:
            if not self._intentional_close:
                log.warning(
                    "Gemini receiver ended (intentional=False, error=%r, "
                    "reconnects=%d, resumption_handle=%s)",
                    self.last_error, self.reconnect_count,
                    bool(self._resumption_handle))
            self.closed.set()

    async def close(self) -> None:
        """Close immediately (stops usage); safe to call twice."""
        self._intentional_close = True
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except (asyncio.CancelledError, Exception):
                pass
            self._recv_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self.closed.set()
