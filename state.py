"""Quota-gating state machine + reconnect backoff (pure, unit-testable).

The core promise: the bot may sit in the voice room 24/7, but a Qwen
session (the thing that burns the 10h free quota) exists ONLY between an
explicit activation (/ask or wake word) and the next hush/idle/max/leave.
"""
from __future__ import annotations

import enum


class BotState(enum.Enum):
    OUT_OF_VOICE = "out_of_voice"   # not in a room; no session, no quota
    SILENT = "silent"               # in room, wake-word listening only; no quota
    ACTIVE = "active"               # Qwen session open; quota burning


class Action(enum.Enum):
    NONE = "none"
    OPEN_SESSION = "open_session"
    CLOSE_SESSION = "close_session"


class QuotaGate:
    """Decides when a Qwen session may open/close. The bot executes actions."""

    def __init__(self) -> None:
        self.state = BotState.OUT_OF_VOICE

    @property
    def session_open(self) -> bool:
        return self.state is BotState.ACTIVE

    @property
    def quota_burning(self) -> bool:
        return self.session_open

    def joined_voice(self) -> Action:
        if self.state is BotState.OUT_OF_VOICE:
            self.state = BotState.SILENT
        return Action.NONE

    def left_voice(self) -> Action:
        was_active = self.session_open
        self.state = BotState.OUT_OF_VOICE
        return Action.CLOSE_SESSION if was_active else Action.NONE

    def ask_command(self) -> Action:
        """ /ask opens a session only from silent-in-voice."""
        if self.state is BotState.SILENT:
            self.state = BotState.ACTIVE
            return Action.OPEN_SESSION
        return Action.NONE

    def wake_word_heard(self) -> Action:
        """Wake word opens a session only while silent in voice.

        While already active it is ignored (no double session); while out
        of voice it cannot happen and is ignored too."""
        if self.state is BotState.SILENT:
            self.state = BotState.ACTIVE
            return Action.OPEN_SESSION
        return Action.NONE

    def hush(self) -> Action:
        """ /hush or spoken «اسكت»: close now, back to silent wake listening."""
        if self.state is BotState.ACTIVE:
            self.state = BotState.SILENT
            return Action.CLOSE_SESSION
        return Action.NONE

    def session_ended(self) -> Action:
        """Idle timeout / max duration / Qwen-side close / error."""
        if self.state is BotState.ACTIVE:
            self.state = BotState.SILENT
            return Action.CLOSE_SESSION
        return Action.NONE

    def open_failed(self) -> None:
        """Opening was attempted but failed: fall back to silent."""
        if self.state is BotState.ACTIVE:
            self.state = BotState.SILENT


class SessionWindow:
    """Gemini 30-minute session window with local audio gating (pure logic).

    The backend session stays OPEN for up to ``max_session_s`` so repeated
    questions reuse it (one daily request instead of one per question), but
    room audio is only streamed during an active turn: from wake word / /ask
    until the answer completes plus a short follow-up grace. Between turns
    the gate is closed — audio goes only to the local wake-word spotter,
    never to Gemini, and the model cannot interject.

    The window closes on hush, after ``idle_close_s`` with no turn, or at
    ``max_session_s`` from opening, whichever comes first.
    """

    def __init__(self, max_session_s: float = 1800.0, idle_close_s: float = 300.0,
                 turn_grace_s: float = 10.0, turn_idle_gate_s: float = 20.0,
                 first_speech_gate_s: float = 120.0) -> None:
        self.max_session_s = max_session_s
        self.idle_close_s = idle_close_s
        self.turn_grace_s = turn_grace_s
        self.turn_idle_gate_s = turn_idle_gate_s
        self.first_speech_gate_s = first_speech_gate_s
        self._heard_in_turn = False
        self.opened_at: float | None = None
        self.turns = 0
        self.turn_active = False
        self._last_turn_activity_at = 0.0
        self._last_speech_at = 0.0
        self._last_output_at = 0.0
        self._grace_until: float | None = None

    @property
    def is_open(self) -> bool:
        return self.opened_at is not None

    def open(self, now: float) -> None:
        self.opened_at = now
        self.turns = 0
        self._last_turn_activity_at = now
        self.begin_turn(now)

    def close(self) -> None:
        self.opened_at = None
        self.turn_active = False
        self._grace_until = None

    def begin_turn(self, now: float) -> bool:
        """Start (or reuse) a turn. Returns False if the window is closed."""
        if not self.is_open:
            return False
        if not self.turn_active:
            self.turns += 1
        self.turn_active = True
        self._heard_in_turn = False
        self._grace_until = None
        self._last_turn_activity_at = now
        self._last_speech_at = now
        return True

    def note_speech(self, now: float) -> None:
        if self.turn_active:
            self._heard_in_turn = True
            self._last_speech_at = now
            self._last_turn_activity_at = now
            if self._grace_until is not None:
                # Follow-up question during grace: same turn continues.
                self._grace_until = None

    def note_output(self, now: float) -> None:
        if self.turn_active:
            self._heard_in_turn = True
            self._last_output_at = now
            self._last_turn_activity_at = now

    def note_turn_complete(self, now: float) -> None:
        """Answer finished: keep gate open for a short follow-up grace."""
        if self.turn_active:
            self._grace_until = now + self.turn_grace_s
            self._last_turn_activity_at = now

    def should_send_audio(self, now: float) -> bool:
        """Gate check; also closes the turn when grace/idle expires."""
        if not self.is_open or not self.turn_active:
            return False
        if self._grace_until is not None and now >= self._grace_until \
                and now - self._last_speech_at >= self.turn_grace_s:
            self.turn_active = False
            self._grace_until = None
            return False
        # Before any speech/output in this turn (/ask just pressed, user
        # about to talk) keep listening far longer than the between-turns
        # idle gate, so a slow start does not close the gate on silence.
        idle_limit = self.turn_idle_gate_s if self._heard_in_turn else max(
            self.turn_idle_gate_s, self.first_speech_gate_s)
        if self._grace_until is None \
                and now - max(self._last_speech_at, self._last_output_at) > idle_limit \
                and self.turns > 0 and now - self.opened_at > idle_limit:
            # No turnComplete and long silence both ways: close the gate
            # (session window itself stays open for the next wake word).
            self.turn_active = False
            return False
        return True

    def expired_reason(self, now: float) -> str | None:
        if not self.is_open:
            return None
        if now - self.opened_at >= self.max_session_s:
            return f"max>{self.max_session_s:.0f}s"
        if not self.turn_active and now - self._last_turn_activity_at >= self.idle_close_s:
            return f"window-idle>{self.idle_close_s:.0f}s"
        return None

    def remaining_s(self, now: float) -> float:
        if not self.is_open:
            return 0.0
        return max(0.0, self.max_session_s - (now - self.opened_at))


FREE_QUOTA_SECONDS = 36_000.0  # 10 hours


def quota_used_percent(session_seconds: float, quota_seconds: float = FREE_QUOTA_SECONDS) -> float:
    """Estimated % of the free quota consumed by open-session time."""
    if quota_seconds <= 0:
        return 0.0
    return max(0.0, session_seconds) / quota_seconds * 100.0


def backoff_delay(attempt: int, base_s: float = 2.0, cap_s: float = 60.0) -> float:
    """Exponential reconnect backoff: 2, 4, 8, ... capped at cap_s."""
    if attempt < 0:
        attempt = 0
    return min(cap_s, base_s * (2 ** attempt))
