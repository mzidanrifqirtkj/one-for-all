"""Resolve the ``auto`` virtual model to a concrete ``provider/model`` ref."""

from collections.abc import Callable, Mapping
from typing import Any

from loguru import logger

from free_claude_code.application.errors import InvalidRequestError

from .classify import Tier, build_context, classify
from .tiers import AUTO_MODEL, TierModels
from .turn import (
    TierLock,
    current_turn_text,
    is_title_request,
    session_key,
    trailing_tool_error_streak,
    turn_key,
)

TIER_LOCK = TierLock()


def is_auto_model(model: object) -> bool:
    return isinstance(model, str) and model.strip() == AUTO_MODEL


def auto_keys(raw: Mapping[str, Any]) -> tuple[str | None, str]:
    messages = raw.get("messages")
    turn_messages: list[object] = messages if isinstance(messages, list) else []
    return session_key(raw.get("metadata")), turn_key(turn_messages)


def select_auto_model(
    raw: Mapping[str, Any],
    models: TierModels,
    lock: TierLock = TIER_LOCK,
    error_streak_limit: int | None = None,
    accepts: Callable[[str], bool] | None = None,
) -> str:
    """Pick the model ref for this request. Logs decisions, never text."""
    messages = raw.get("messages")
    if not isinstance(messages, list):
        raise InvalidRequestError("auto model requires a messages list.")
    tools = raw.get("tools")
    has_tools = bool(tools)

    if is_title_request(messages, has_tools=has_tools):
        chosen_tier, ref = _choose(models.candidates(Tier.LIGHT), accepts)
        logger.debug("AUTO title request -> tier={} model={}", chosen_tier, ref)
        return ref

    text = current_turn_text(messages) or ""
    decision = classify(
        build_context(text, message_count=len(messages), has_tools=has_tools)
    )
    session, turn = auto_keys(raw)
    # No session_id: decide per request, no lock (avoids sharing a lock across sessions).
    locked_tier = (
        decision.tier if session is None else lock.decide(session, turn, decision.tier)
    )
    if (
        session is not None
        and error_streak_limit is not None
        and trailing_tool_error_streak(messages) >= error_streak_limit
    ):
        lock.escalate(session, turn, "tool_error_streak")
        locked_tier = lock.decide(session, turn, locked_tier)
    chosen_tier, ref = _choose(models.candidates(locked_tier), accepts)
    logger.info(
        "AUTO decision: proposed={} locked={} served={} model={} signals={} turn={}",
        decision.tier.value,
        locked_tier.value,
        chosen_tier.value,
        ref,
        ",".join(decision.reasons),
        turn,
    )
    return ref


def _choose(
    candidates: tuple[tuple[Tier, str], ...],
    accepts: Callable[[str], bool] | None,
) -> tuple[Tier, str]:
    """First candidate the request fits. If none fit, send the first and let the provider fail."""
    if not candidates:
        raise InvalidRequestError(
            "model 'auto' is selected but no AUTO_*_MODELS are configured."
        )
    if accepts is None:
        return candidates[0]
    for tier, ref in candidates:
        if accepts(ref):
            return tier, ref
        logger.info("AUTO skip model={} reason=capability", ref)
    logger.warning("AUTO no capable model; sending {}", candidates[0][1])
    return candidates[0]
