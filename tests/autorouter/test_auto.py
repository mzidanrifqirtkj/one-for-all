import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.autorouter.auto import select_auto_model
from free_claude_code.autorouter.classify import Tier
from free_claude_code.autorouter.tiers import TierModels, parse_tier_models
from free_claude_code.autorouter.turn import (
    TierLock,
    current_turn_text,
    human_text,
    is_title_request,
    session_key,
)


def test_tier_lock_forgets_entries_after_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr("free_claude_code.autorouter.turn.monotonic", lambda: clock[0])
    lock = TierLock(ttl_seconds=60)

    assert lock.decide("s", "t", Tier.HEAVY) is Tier.HEAVY
    clock[0] += 61
    assert lock.decide("s", "t", Tier.LIGHT) is Tier.LIGHT


REMINDER = {"type": "text", "text": "<system-reminder>hook context</system-reminder>"}
MODELS = TierModels(
    light=("openrouter/light",),
    standard=("openrouter/standard",),
    heavy=("openrouter/heavy",),
)


def test_reminder_blocks_are_not_human_text() -> None:
    message = {
        "role": "user",
        "content": [REMINDER, {"type": "text", "text": "halo"}],
    }
    assert human_text(message) == "halo"


def test_tool_result_only_message_is_not_a_turn_start() -> None:
    message = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "x", "content": "ok"}],
    }
    assert human_text(message) is None


def test_bare_string_prompt_counts_as_human_text() -> None:
    assert human_text({"role": "user", "content": "dan 3+3?"}) == "dan 3+3?"


def test_turn_key_differs_for_repeated_prompt_in_new_turn() -> None:
    from free_claude_code.autorouter.turn import turn_key

    first = [
        {"role": "user", "content": "fix the bug"},
        {"role": "assistant", "content": "done"},
    ]
    second = [*first, {"role": "user", "content": "fix the bug"}]
    assert turn_key(first) != turn_key(second)


def test_turn_key_stays_stable_across_tool_continuation() -> None:
    from free_claude_code.autorouter.turn import turn_key

    start = [{"role": "user", "content": "fix the bug"}]
    continuation = [
        *start,
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
        },
    ]
    assert turn_key(start) == turn_key(continuation)


def test_current_turn_skips_trailing_tool_results() -> None:
    messages = [
        {"role": "user", "content": "refactor the parser"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x"}]},
    ]
    assert current_turn_text(messages) == "refactor the parser"


def test_title_request_has_no_tools_and_no_assistant_turn() -> None:
    messages = [{"role": "user", "content": "<session>summary</session>"}]
    assert is_title_request(messages, has_tools=False)
    assert not is_title_request(messages, has_tools=True)


def test_session_key_reads_session_id_from_user_id() -> None:
    metadata = {"user_id": '{"session_id": "abc-123"}'}
    assert session_key(metadata) == "abc-123"


def test_session_key_is_none_without_session_id() -> None:
    assert session_key(None) is None
    assert session_key({"user_id": "not-json"}) is None


def test_tier_lock_only_escalates_within_a_turn() -> None:
    lock = TierLock()
    assert lock.decide("s", "t", Tier.STANDARD) is Tier.STANDARD
    assert lock.decide("s", "t", Tier.LIGHT) is Tier.STANDARD
    assert lock.decide("s", "t", Tier.HEAVY) is Tier.HEAVY


def test_escalate_raises_one_tier_and_stops_at_standard() -> None:
    lock = TierLock()
    assert lock.decide("s", "t", Tier.LIGHT) is Tier.LIGHT
    lock.escalate("s", "t", "test")
    assert lock.decide("s", "t", Tier.LIGHT) is Tier.STANDARD
    lock.escalate("s", "t", "test")
    lock.escalate("s", "t", "test")
    assert lock.decide("s", "t", Tier.LIGHT) is Tier.STANDARD


def test_escalate_is_scoped_to_its_turn() -> None:
    lock = TierLock()
    lock.escalate("s", "t1", "test")
    assert lock.decide("s", "t2", Tier.LIGHT) is Tier.LIGHT


def test_select_routes_light_turn_to_light_model() -> None:
    raw = {"messages": [{"role": "user", "content": "halo"}]}
    assert select_auto_model(raw, MODELS, TierLock()) == "openrouter/light"


def test_follow_up_turn_is_locked_to_escalated_tier() -> None:
    lock = TierLock()
    first = {
        "messages": [{"role": "user", "content": "refactor the parser"}],
        "tools": [{"name": "Bash"}],
    }
    assert select_auto_model(first, MODELS, lock) == "openrouter/heavy"
    # Same turn, later request with a tool_result; must stay HEAVY even if the
    # classifier would say LIGHT on its own.
    later = {
        "messages": [
            {"role": "user", "content": "refactor the parser"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1"}]},
        ],
        "tools": [{"name": "Bash"}],
    }
    assert select_auto_model(later, MODELS, lock) == "openrouter/heavy"


def test_missing_tier_falls_back_to_configured_tier() -> None:
    only_heavy = TierModels(light=(), standard=(), heavy=("openrouter/heavy",))
    raw = {
        "messages": [{"role": "user", "content": "halo"}],
        "tools": [{"name": "Bash"}],
    }
    assert select_auto_model(raw, only_heavy, TierLock()) == "openrouter/heavy"


def test_no_configured_models_is_invalid_request() -> None:
    empty = TierModels(light=(), standard=(), heavy=())
    raw = {"messages": [{"role": "user", "content": "halo"}]}
    with pytest.raises(InvalidRequestError):
        select_auto_model(raw, empty, TierLock())


def test_parse_tier_models_rejects_bare_model_name() -> None:
    with pytest.raises(ValueError):
        parse_tier_models("just-a-model")


def test_parse_tier_models_splits_and_trims() -> None:
    assert parse_tier_models(" a/x , b/y ") == ("a/x", "b/y")


def _error_turn(streak: int) -> dict[str, object]:
    messages: list[object] = [{"role": "user", "content": "tolong cek file ini"}]
    for i in range(streak):
        messages.append({"role": "assistant", "content": "cek"})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": str(i), "is_error": True}
                ],
            }
        )
    return {"messages": messages, "tools": [{"name": "Bash"}]}


def test_error_streak_counts_only_trailing_errors() -> None:
    from free_claude_code.autorouter.turn import trailing_tool_error_streak

    messages = _error_turn(2)["messages"]
    assert isinstance(messages, list)
    assert trailing_tool_error_streak(messages) == 2
    messages.append({"role": "assistant", "content": "ok"})
    messages.append(
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x"}]}
    )
    assert trailing_tool_error_streak(messages) == 0


def test_error_streak_escalates_light_to_standard() -> None:
    lock = TierLock()
    raw = _error_turn(3)
    assert select_auto_model(raw, MODELS, lock, error_streak_limit=3) == (
        "openrouter/standard"
    )
    # Escalated tier stays for the rest of the turn; below limit is not a trigger.
    assert select_auto_model(_error_turn(1), MODELS, lock) == "openrouter/standard"


def test_error_streak_below_limit_does_not_escalate() -> None:
    raw = _error_turn(2)
    baseline = select_auto_model(raw, MODELS, TierLock())
    assert select_auto_model(raw, MODELS, TierLock(), error_streak_limit=3) == baseline


def test_error_streak_never_moves_heavy_down() -> None:
    lock = TierLock()
    heavy = {
        "messages": [{"role": "user", "content": "refactor seluruh architecture"}],
        "tools": [{"name": "Bash"}],
    }
    assert select_auto_model(heavy, MODELS, lock) == "openrouter/heavy"
    later = {
        "messages": [
            {"role": "user", "content": "refactor seluruh architecture"},
            {"role": "assistant", "content": "ok"},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "1", "is_error": True}
                ],
            },
        ],
        "tools": [{"name": "Bash"}],
    }
    assert (
        select_auto_model(later, MODELS, lock, error_streak_limit=1)
        == "openrouter/heavy"
    )
