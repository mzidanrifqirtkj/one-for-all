"""Turn detection and per-turn tier locking for the ``auto`` model."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from threading import Lock
from time import monotonic

from loguru import logger

from .classify import Tier

_REMINDER_PREFIX = "<system-reminder>"
_MAX_LOCKS = 1024
_LOCK_TTL_SECONDS = 6 * 60 * 60


def human_text(message: Mapping[str, object]) -> str | None:
    """Return the human-authored text of a user message, or None if there is none."""
    if message.get("role") != "user":
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content if content.strip() else None
    if not isinstance(content, list):
        return None
    texts: list[str] = []
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "text":
            continue
        text = block.get("text")
        if (
            isinstance(text, str)
            and text.strip()
            and not text.lstrip().startswith(_REMINDER_PREFIX)
        ):
            texts.append(text)
    return texts[-1] if texts else None


def current_turn_text(messages: Sequence[object]) -> str | None:
    """Return the human text that starts the current turn (the latest one)."""
    for message in reversed(messages):
        if isinstance(message, Mapping):
            text = human_text(message)
            if text is not None:
                return text
    return None


def trailing_tool_error_streak(messages: Sequence[object]) -> int:
    """Count consecutive is_error tool_results at the end of the current turn."""
    streak = 0
    for message in reversed(messages):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        if human_text(message) is not None:
            break
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if not isinstance(block, Mapping) or block.get("type") != "tool_result":
                continue
            if block.get("is_error") is not True:
                return streak
            streak += 1
    return streak


def is_title_request(messages: Sequence[object], *, has_tools: bool) -> bool:
    """Claude Code title generation: no tools and no earlier assistant reply."""
    if has_tools:
        return False
    return not any(
        isinstance(m, Mapping) and m.get("role") == "assistant" for m in messages
    )


def session_key(metadata: Mapping[str, object] | None) -> str | None:
    """``session_id`` parsed from the JSON string in ``metadata.user_id``, or None."""
    raw = metadata.get("user_id") if metadata else None
    if isinstance(raw, str):
        parsed: object
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, Mapping):
            session_id = parsed.get("session_id")
            if isinstance(session_id, str):
                return session_id
    return None


def turn_key(messages: Sequence[object]) -> str:
    """Identify the current turn by its position and its opening human text.

    The index of the latest human message is stable across tool continuations
    (new messages are appended after it) but differs when the same prompt is
    repeated in a later turn, so a stale lock is not reused.
    """
    text = ""
    index = -1
    for position, message in enumerate(messages):
        if isinstance(message, Mapping):
            found = human_text(message)
            if found is not None:
                text = found
                index = position
    return hashlib.sha256(f"{index}:{text}".encode()).hexdigest()[:16]


class TierLock:
    """Bounded in-memory map of (session, turn) -> tier. Tier only moves up."""

    def __init__(self, ttl_seconds: float = _LOCK_TTL_SECONDS) -> None:
        self._locks: OrderedDict[tuple[str, str], tuple[Tier, float]] = OrderedDict()
        self._ttl = ttl_seconds
        self._mutex = Lock()

    def _current(self, key: tuple[str, str], now: float) -> Tier | None:
        entry = self._locks.get(key)
        if entry is None or now - entry[1] > self._ttl:
            self._locks.pop(key, None)
            return None
        return entry[0]

    def _store(self, key: tuple[str, str], tier: Tier, now: float) -> None:
        self._locks[key] = (tier, now)
        self._locks.move_to_end(key)
        while len(self._locks) > _MAX_LOCKS:
            self._locks.popitem(last=False)

    def decide(self, session: str, turn: str, proposed: Tier) -> Tier:
        key = (session, turn)
        now = monotonic()
        with self._mutex:
            current = self._current(key, now)
            chosen = (
                proposed
                if current is None
                else max(current, proposed, key=_RANK.__getitem__)
            )
            self._store(key, chosen, now)
            return chosen

    def escalate(self, session: str, turn: str, reason: str) -> None:
        """Raise the locked tier one step, capped at STANDARD. Never lowers it."""
        key = (session, turn)
        now = monotonic()
        with self._mutex:
            current = self._current(key, now) or Tier.LIGHT
            chosen = _NEXT_TIER[current]
            if chosen is not current:
                logger.info(
                    "AUTO escalated tier {} -> {} reason={}",
                    current.name,
                    chosen.name,
                    reason,
                )
            self._store(key, chosen, now)


_RANK = {Tier.LIGHT: 0, Tier.STANDARD: 1, Tier.HEAVY: 2}
# Escalation is capped at STANDARD: HEAVY is only chosen by the classifier.
_NEXT_TIER = {
    Tier.LIGHT: Tier.STANDARD,
    Tier.STANDARD: Tier.STANDARD,
    Tier.HEAVY: Tier.HEAVY,
}
