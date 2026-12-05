"""Turn detection and per-turn tier locking for the ``auto`` model."""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from threading import Lock

from loguru import logger

from .classify import Tier

_REMINDER_PREFIX = "<system-reminder>"
_MAX_LOCKS = 1024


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
    """Identify the current turn by hashing the human text that started it."""
    text = current_turn_text(messages) or ""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class TierLock:
    """Bounded in-memory map of (session, turn) -> tier. Tier only moves up."""

    def __init__(self) -> None:
        self._locks: OrderedDict[tuple[str, str], Tier] = OrderedDict()
        self._mutex = Lock()

    def decide(self, session: str, turn: str, proposed: Tier) -> Tier:
        key = (session, turn)
        with self._mutex:
            current = self._locks.get(key)
            if current is None:
                chosen = proposed
            else:
                chosen = max(current, proposed, key=_RANK.__getitem__)
            self._locks[key] = chosen
            self._locks.move_to_end(key)
            while len(self._locks) > _MAX_LOCKS:
                self._locks.popitem(last=False)
            return chosen

    def escalate(self, session: str, turn: str) -> None:
        """Raise the locked tier one step after a provider failure, capped at STANDARD."""
        key = (session, turn)
        with self._mutex:
            current = self._locks.get(key, Tier.LIGHT)
            self._locks[key] = _NEXT_TIER[current]
            if self._locks[key] is not current:
                logger.info(
                    "AUTO escalated tier {} -> {}", current.name, self._locks[key].name
                )
            self._locks.move_to_end(key)
            while len(self._locks) > _MAX_LOCKS:
                self._locks.popitem(last=False)


_RANK = {Tier.LIGHT: 0, Tier.STANDARD: 1, Tier.HEAVY: 2}
# Escalation is capped at STANDARD: HEAVY is only chosen by the classifier.
_NEXT_TIER = {
    Tier.LIGHT: Tier.STANDARD,
    Tier.STANDARD: Tier.STANDARD,
    Tier.HEAVY: Tier.HEAVY,
}
