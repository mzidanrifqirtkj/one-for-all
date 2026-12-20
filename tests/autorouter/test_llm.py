import asyncio
import json

import pytest

from free_claude_code.autorouter.auto import route_auto_async
from free_claude_code.autorouter.classify import Tier
from free_claude_code.autorouter.llm import (
    LlmClassifier,
    cache_key,
    chat_completion_text,
    normalize_prompt,
    parse_verdict,
)
from free_claude_code.autorouter.privacy import PrivacyPolicy
from free_claude_code.autorouter.tiers import TierModels
from free_claude_code.autorouter.turn import TierLock

SECRET = "OPENROUTER_API_KEY=sk-or-v1-0123456789abcdef0123456789abcdef"


def test_normalize_prompt_collapses_whitespace_and_truncates() -> None:
    assert normalize_prompt("  Refactor\n\n  This\tcode ") == "refactor this code"
    assert normalize_prompt("abcdef", 3) == "abc"


def test_cache_key_is_stable_and_short() -> None:
    assert cache_key("abc") == cache_key("abc")
    assert cache_key("abc") != cache_key("abd")
    assert len(cache_key("abc")) == 16


def test_parse_verdict_accepts_wrapped_json_and_rejects_noise() -> None:
    assert parse_verdict('{"tier": "HEAVY", "reason": "big"}') is Tier.HEAVY
    assert parse_verdict('sure: {"tier": "light"} done') is Tier.LIGHT
    assert parse_verdict('{"tier": "ludicrous"}') is None
    assert parse_verdict("no json here") is None
    assert parse_verdict('{"reason": "missing tier"}') is None


def test_chat_completion_text_reads_content() -> None:
    body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
    assert chat_completion_text(body) == "hi"
    assert chat_completion_text(b"not json") == ""
    assert chat_completion_text(b'{"choices": []}') == ""


@pytest.mark.asyncio
async def test_classify_returns_tier_from_provider() -> None:
    calls: list[tuple[str, str]] = []

    async def ask(system: str, prompt: str) -> str:
        calls.append((system, prompt))
        return '{"tier": "heavy", "reason": "multi-file refactor"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    assert await classifier.classify("Refactor the storage layer") is Tier.HEAVY
    assert len(calls) == 1
    assert calls[0][1] == "refactor the storage layer"


@pytest.mark.asyncio
async def test_invalid_json_falls_back_to_heuristic() -> None:
    async def ask(system: str, prompt: str) -> str:
        return "I think this is probably hard?"

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    assert await classifier.classify("do the thing") is None


@pytest.mark.asyncio
async def test_timeout_falls_back_to_heuristic() -> None:
    async def ask(system: str, prompt: str) -> str:
        await asyncio.sleep(5)
        return '{"tier": "heavy"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier", timeout=0.01)
    assert await classifier.classify("do the thing") is None


@pytest.mark.asyncio
async def test_provider_error_falls_back_to_heuristic() -> None:
    async def ask(system: str, prompt: str) -> str:
        raise RuntimeError("boom")

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    assert await classifier.classify("do the thing") is None


@pytest.mark.asyncio
async def test_cache_hit_skips_the_provider_call() -> None:
    calls = 0

    async def ask(system: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"tier": "standard"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    assert await classifier.classify("Format   this file") is Tier.STANDARD
    assert await classifier.classify("format this file") is Tier.STANDARD
    assert calls == 1


@pytest.mark.asyncio
async def test_shared_cache_survives_across_classifier_instances() -> None:
    from collections import OrderedDict

    calls = 0

    async def ask(system: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"tier": "standard"}'

    shared: OrderedDict[str, Tier] = OrderedDict()
    first = LlmClassifier(ask=ask, model="provider/classifier", cache=shared)
    second = LlmClassifier(ask=ask, model="provider/classifier", cache=shared)
    assert await first.classify("format this file") is Tier.STANDARD
    assert await second.classify("format this file") is Tier.STANDARD
    assert calls == 1


@pytest.mark.asyncio
async def test_cache_is_bounded() -> None:
    async def ask(system: str, prompt: str) -> str:
        return '{"tier": "light"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier", cache_size=2)
    for text in ("a", "b", "c"):
        assert await classifier.classify(text) is Tier.LIGHT
    assert len(classifier._cache) == 2


@pytest.mark.asyncio
async def test_uppercase_env_secret_blocks_before_normalization() -> None:
    """The env_secret regex is case-sensitive; lowercasing first lets it through."""
    calls = 0

    async def ask(system: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"tier": "heavy"}'

    policy = PrivacyPolicy(
        no_train=frozenset({"provider/trusted"}),
        sensitive_mode=False,
        block_on_secret=True,
    )
    classifier = LlmClassifier(
        ask=ask, model="provider/free", policy=policy, timeout=1.0
    )
    assert (
        await classifier.classify("use DATABASE_PASSWORD=supersecret123 here") is None
    )
    assert calls == 0


@pytest.mark.asyncio
async def test_secret_blocks_non_no_train_model() -> None:
    calls = 0

    async def ask(system: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"tier": "heavy"}'

    policy = PrivacyPolicy(
        no_train=frozenset({"provider/trusted"}),
        sensitive_mode=False,
        block_on_secret=True,
    )
    classifier = LlmClassifier(
        ask=ask, model="provider/free", policy=policy, timeout=1.0
    )
    assert await classifier.classify(SECRET) is None
    assert calls == 0


@pytest.mark.asyncio
async def test_secret_reaches_a_no_train_model() -> None:
    async def ask(system: str, prompt: str) -> str:
        return '{"tier": "heavy"}'

    policy = PrivacyPolicy(
        no_train=frozenset({"provider/trusted"}),
        sensitive_mode=False,
        block_on_secret=True,
    )
    classifier = LlmClassifier(ask=ask, model="provider/trusted", policy=policy)
    assert await classifier.classify(SECRET) is Tier.HEAVY


@pytest.mark.asyncio
async def test_sensitive_mode_blocks_any_non_no_train_model() -> None:
    async def ask(system: str, prompt: str) -> str:
        return '{"tier": "heavy"}'

    policy = PrivacyPolicy(
        no_train=frozenset({"provider/trusted"}),
        sensitive_mode=True,
        block_on_secret=True,
    )
    classifier = LlmClassifier(ask=ask, model="provider/free", policy=policy)
    assert await classifier.classify("plain prompt") is None


@pytest.mark.asyncio
async def test_route_uses_classifier_only_when_second_opinion_is_needed() -> None:
    calls = 0

    async def ask(system: str, prompt: str) -> str:
        nonlocal calls
        calls += 1
        return '{"tier": "heavy"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    models = TierModels(
        light=("p/light",), standard=("p/standard",), heavy=("p/heavy",)
    )
    confident = {
        "messages": [{"role": "user", "content": "refactor the parser"}],
        "tools": [{"name": "Bash"}],
    }
    decided = await route_auto_async(
        confident, models, TierLock(), classifier=classifier
    )
    assert decided.model == "p/heavy"
    assert calls == 0

    ambiguous = {
        "messages": [
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "hai"},
            {"role": "user", "content": "please update the widget"},
        ],
    }
    decided = await route_auto_async(
        ambiguous, models, TierLock(), classifier=classifier
    )
    assert calls == 1
    assert decided.proposed is Tier.HEAVY
    assert "llm_classifier" in decided.reasons


@pytest.mark.asyncio
async def test_classifier_never_lowers_the_heuristic_tier() -> None:
    async def ask(system: str, prompt: str) -> str:
        return '{"tier": "light"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    models = TierModels(
        light=("p/light",), standard=("p/standard",), heavy=("p/heavy",)
    )
    raw = {
        "messages": [
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "hai"},
            {"role": "user", "content": "please update the widget"},
        ],
    }
    decided = await route_auto_async(raw, models, TierLock(), classifier=classifier)
    assert decided.proposed is Tier.STANDARD
    assert decided.model == "p/standard"


@pytest.mark.asyncio
async def test_classifier_latency_reaches_the_decision() -> None:
    async def ask(system: str, prompt: str) -> str:
        await asyncio.sleep(0.01)
        return '{"tier": "heavy"}'

    classifier = LlmClassifier(ask=ask, model="provider/classifier")
    models = TierModels(
        light=("p/light",), standard=("p/standard",), heavy=("p/heavy",)
    )
    raw = {
        "messages": [
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "hai"},
            {"role": "user", "content": "please update the widget"},
        ],
    }
    decided = await route_auto_async(raw, models, TierLock(), classifier=classifier)
    assert decided.proposed is Tier.HEAVY
    assert decided.classifier_ms >= 10
