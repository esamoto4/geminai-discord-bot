"""Pure PCM helpers (no Discord/Qwen imports, so they are easy to test).

Formats used by the bot:
- Discord receive/playback: 48 kHz, stereo, signed 16-bit little-endian PCM.
- Qwen input:               16 kHz, mono,   signed 16-bit little-endian PCM.
- Qwen output:              24 kHz, mono,   signed 16-bit little-endian PCM.
"""
from __future__ import annotations

import math
import struct
from array import array

DISCORD_RATE = 48_000
QWEN_IN_RATE = 16_000
QWEN_OUT_RATE = 24_000
FRAME_MS = 20
# One 20 ms Discord frame: 960 samples/channel * 2 channels * 2 bytes.
DISCORD_FRAME_BYTES = DISCORD_RATE * FRAME_MS // 1000 * 2 * 2  # 3840
# One 20 ms Qwen input frame: 320 samples * 2 bytes.
QWEN_IN_FRAME_BYTES = QWEN_IN_RATE * FRAME_MS // 1000 * 2  # 640


def _samples(pcm: bytes) -> array:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    out = array("h")
    out.frombytes(pcm)
    if struct.pack("=h", 1) != struct.pack("<h", 1):  # big-endian host
        out.byteswap()
    return out


def _bytes(samples) -> bytes:
    out = array("h", samples)
    if struct.pack("=h", 1) != struct.pack("<h", 1):
        out.byteswap()
    return out.tobytes()


def _clip(value: int) -> int:
    return -32768 if value < -32768 else 32767 if value > 32767 else value


def stereo_to_mono(pcm_stereo: bytes) -> bytes:
    s = _samples(pcm_stereo)
    mono = [ (s[i] + s[i + 1]) // 2 for i in range(0, len(s) - 1, 2) ]
    return _bytes(mono)


def mono_to_stereo(pcm_mono: bytes) -> bytes:
    s = _samples(pcm_mono)
    stereo = array("h", bytes(4 * len(s)))
    for i, v in enumerate(s):
        stereo[2 * i] = v
        stereo[2 * i + 1] = v
    return _bytes(stereo)


def resample_mono(pcm_mono: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of mono PCM16. Good enough for speech."""
    if src_rate == dst_rate:
        return pcm_mono
    s = _samples(pcm_mono)
    if not s:
        return b""
    n_out = max(1, round(len(s) * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    out = array("h", bytes(2 * n_out))
    last = len(s) - 1
    for i in range(n_out):
        pos = i * ratio
        idx = int(pos)
        if idx >= last:
            out[i] = s[last]
        else:
            frac = pos - idx
            out[i] = _clip(round(s[idx] * (1.0 - frac) + s[idx + 1] * frac))
    return _bytes(out)


def discord_frame_to_qwen(pcm_stereo_48k: bytes) -> bytes:
    """48 kHz stereo -> 16 kHz mono (one 20 ms frame in, one frame out)."""
    return resample_mono(stereo_to_mono(pcm_stereo_48k), DISCORD_RATE, QWEN_IN_RATE)


def qwen_output_to_discord(pcm_mono_24k: bytes) -> bytes:
    """24 kHz mono -> 48 kHz stereo for Discord playback."""
    return mono_to_stereo(resample_mono(pcm_mono_24k, QWEN_OUT_RATE, DISCORD_RATE))


def mix_stereo_frames(frames: list[bytes]) -> bytes:
    """Mix several same-format stereo PCM chunks sample-by-sample with clipping.

    Shorter frames are treated as silence after their end; the result is as
    long as the longest input.
    """
    if not frames:
        return b""
    decoded = [_samples(f) for f in frames]
    n = max(len(d) for d in decoded)
    out = array("h", bytes(2 * n))
    for d in decoded:
        for i, v in enumerate(d):
            out[i] = _clip(out[i] + v)
    return _bytes(out)


def rms(pcm: bytes) -> float:
    s = _samples(pcm)
    if not s:
        return 0.0
    return math.sqrt(sum(v * v for v in s) / len(s))
