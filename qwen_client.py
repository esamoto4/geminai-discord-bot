"""Minimal async client for Alibaba Qwen-Audio-4-Live over WebSocket.

Event names/shapes follow the official QwenCloud / Model Studio docs:
- connect: wss://{workspace}.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/live?model=qwen-audio-4-live
- send `session.update` (model "beta", delegation {"type": "none"}), wait `session.updated`
- send audio: `session.input_audio.append` with base64 16 kHz mono PCM16
- receive audio: `session.output_audio.delta`, `delta` = base64 24 kHz mono PCM16
- close: `session.close`, server replies `session.closed`
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import Awaitable, Callable, Optional

log = logging.getLogger("qwen_client")

INSTRUCTIONS = (
    "اسمك عماد، وأنت مساعد صوتي داخل روم Discord مع عصام وأصدقائه. "
    "إذا نادوك «عماد» أو «يا عماد» فالمقصود أنت، ولو نادوك بأسمائك القديمة "
    "«محمود» أو «يا محمود» أو «جيميناي» أو «يا جيميناي» فالمقصود أنت بعد. "
    "تكلم بالعربية وبلهجة سعودية بسيطة قدر الإمكان. "
    "مهمتك الأساسية التحقق من المعلومات والإجابة عن الأسئلة بسرعة وباختصار شديد: "
    "جملة أو جملتين غالبًا. لا تبدأ الكلام من نفسك، ولا تقاطع السوالف، "
    "ولا ترد إلا إذا وُجّه لك سؤال أو طُلب منك التحقق. "
    "إذا ما كنت متأكد من معلومة قل بوضوح: ما أنا متأكد، ولا تخترع أرقامًا أو مصادر. "
    "إذا سألوك عن شيء يحتاج بحثًا حيًا قل إنك ما تقدر تتحقق منه الآن."
)


def build_url(workspace_id: str) -> str:
    return (
        f"wss://{workspace_id}.ap-southeast-1.maas.aliyuncs.com"
        "/api-ws/v1/live?model=qwen-audio-4-live"
    )


def session_update_payload(instructions: str = INSTRUCTIONS, voice: str = "zhixia") -> dict:
    return {
        "type": "session.update",
        "event_id": f"evt_{uuid.uuid4().hex[:16]}",
        "session": {
            "model": "beta",
            "modalities": ["text", "audio"],
            "voice": voice,
            "instructions": instructions,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "delegation": {"type": "none"},
        },
    }


def input_audio_payload(pcm_16k_mono: bytes) -> dict:
    return {
        "type": "session.input_audio.append",
        "audio": base64.b64encode(pcm_16k_mono).decode("ascii"),
    }


def session_close_payload() -> dict:
    return {"type": "session.close", "event_id": f"evt_{uuid.uuid4().hex[:16]}"}


def extract_input_transcript(event: dict) -> str:
    """User-speech transcript text from a Qwen event, else "".

    Only input (user) transcripts count — never the bot's own output, so the
    bot cannot hush itself. Field name varies by event revision
    (delta/transcript/text), so accept any of them."""
    etype = str(event.get("type") or "")
    if "input_transcript" not in etype and "input_audio_transcription" not in etype:
        return ""
    for key in ("delta", "transcript", "text"):
        value = event.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


class QwenLiveSession:
    """One Qwen-Audio-4-Live session. Created only on /ask, closed on /hush."""

    def __init__(
        self,
        workspace_id: str,
        api_key: str,
        on_audio: Callable[[bytes], Awaitable[None]],
        on_event: Optional[Callable[[dict], Awaitable[None]]] = None,
        instructions: str = INSTRUCTIONS,
        voice: str = "zhixia",
    ) -> None:
        self._url = build_url(workspace_id)
        self._api_key = api_key  # never logged
        self._on_audio = on_audio
        self._on_event = on_event
        self._instructions = instructions
        self._voice = voice
        self._ws = None
        self._recv_task: Optional[asyncio.Task] = None
        self._send_lock = asyncio.Lock()
        self.closed = asyncio.Event()
        self.last_error: Optional[str] = None

    async def connect(self, timeout: float = 20.0) -> None:
        import websockets  # local import so unit tests don't need the package

        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(self._url, additional_headers=headers),
                timeout=timeout,
            )
        except TypeError:  # older websockets versions
            self._ws = await asyncio.wait_for(
                websockets.connect(self._url, extra_headers=headers),
                timeout=timeout,
            )
        await self._send(session_update_payload(self._instructions, self._voice))
        # Wait for session.updated (skipping session.created etc.).
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("Qwen session.updated not received in time")
            raw = await asyncio.wait_for(self._ws.recv(), timeout=remaining)
            event = json.loads(raw)
            etype = event.get("type")
            if etype == "session.updated":
                break
            if etype == "error":
                raise RuntimeError(f"Qwen error: {event.get('error') or event}")
            log.debug("qwen pre-update event: %s", etype)
        self._recv_task = asyncio.create_task(self._receiver())

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            raise RuntimeError("Qwen session is not connected")
        async with self._send_lock:
            await self._ws.send(json.dumps(payload))

    async def send_audio(self, pcm_16k_mono: bytes) -> None:
        if self.closed.is_set() or self._ws is None:
            return
        await self._send(input_audio_payload(pcm_16k_mono))

    async def _receiver(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    event = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                etype = event.get("type")
                if etype == "session.output_audio.delta":
                    delta = event.get("delta") or ""
                    if delta:
                        await self._on_audio(base64.b64decode(delta))
                elif etype == "error":
                    self.last_error = str(event.get("error") or event)
                    log.warning("Qwen error event: %s", self.last_error)
                elif etype == "session.closed":
                    break
                if self._on_event is not None:
                    await self._on_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # connection dropped etc.
            self.last_error = repr(exc)
            log.warning("Qwen receiver stopped: %s", exc)
        finally:
            self.closed.set()

    async def close(self) -> None:
        """Close immediately to stop quota usage; safe to call twice."""
        if self._ws is not None and not self.closed.is_set():
            try:
                await asyncio.wait_for(self._send(session_close_payload()), timeout=3)
            except Exception:
                pass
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
