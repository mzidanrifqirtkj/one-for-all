"""End-to-end checks for the ``auto`` virtual model against fake providers."""

import json
from typing import Any

from fastapi.testclient import TestClient

from free_claude_code.config.settings import Settings
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
)
from tests.api.model_fallback_support import (
    ControlledFallbackProvider,
    fallback_client,
)

LIGHT_REF = "nvidia_nim/light-model"
HEAVY_REF = "groq/heavy-model"
STANDARD_REF = "open_router/standard-model"
TOOLS = [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}]


def _settings(*, enabled: bool) -> Settings:
    return Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=enabled,
        auto_light_models=LIGHT_REF,
        auto_standard_models=LIGHT_REF,
        auto_heavy_models=HEAVY_REF,
    )


def _payload(session: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "auto",
        "messages": messages,
        "tools": TOOLS,
        "max_tokens": 32,
        "stream": False,
        "metadata": {"user_id": json.dumps({"session_id": session})},
    }


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def _tool_use() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}],
    }


def _tool_result() -> dict[str, Any]:
    return {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}],
    }


def _providers() -> tuple[ControlledFallbackProvider, ControlledFallbackProvider]:
    light = ControlledFallbackProvider(text="ok")
    heavy = ControlledFallbackProvider(text="ok")
    return light, heavy


def test_auto_routes_trivial_turn_to_light_and_hard_turn_to_heavy() -> None:
    light, heavy = _providers()
    with fallback_client(
        light,
        heavy,
        settings=_settings(enabled=True),
    ) as client:
        trivial = client.post(
            "/v1/messages",
            json=_payload(
                "e2e-trivial", [_user("tolong perbaiki typo di README baris 12")]
            ),
        )
        hard = client.post(
            "/v1/messages",
            json=_payload(
                "e2e-hard",
                [_user("debug a race condition that shows up in the worker queue")],
            ),
        )

    assert trivial.status_code == 200
    assert hard.status_code == 200
    assert light.stream_models == ["light-model"]
    assert heavy.stream_models == ["heavy-model"]


def test_tool_result_continuation_keeps_locked_tier() -> None:
    light, heavy = _providers()
    with fallback_client(
        light,
        heavy,
        settings=_settings(enabled=True),
    ) as client:
        first = _payload(
            "e2e-lock", [_user("debug a race condition in the worker queue")]
        )
        client.post("/v1/messages", json=first)
        continuation = _payload(
            "e2e-lock",
            [
                _user("debug a race condition in the worker queue"),
                _tool_use(),
                _tool_result(),
            ],
        )
        response = client.post("/v1/messages", json=continuation)

    assert response.status_code == 200
    assert heavy.stream_models == ["heavy-model", "heavy-model"]
    assert light.stream_models == []


def _listed_model_ids(client: TestClient) -> set[str]:
    data: list[dict[str, str]] = client.get("/v1/models").json()["data"]
    return {entry["id"] for entry in data}


def test_auto_model_is_listed_only_when_routing_enabled() -> None:
    light, heavy = _providers()
    with fallback_client(light, heavy, settings=_settings(enabled=True)) as client:
        enabled_ids = _listed_model_ids(client)
    with fallback_client(light, heavy, settings=_settings(enabled=False)) as client:
        disabled_ids = _listed_model_ids(client)

    assert "auto" in enabled_ids
    assert "auto" not in disabled_ids


def test_context_overflow_escalates_next_request_in_same_turn() -> None:
    light = ControlledFallbackProvider(
        failure=context_window_exceeded_provider_failure()
    )
    standard = ControlledFallbackProvider(text="ok")
    settings = Settings(
        model="nvidia_nim/primary-model",
        auto_routing_enabled=True,
        auto_light_models=LIGHT_REF,
        auto_standard_models=STANDARD_REF,
        auto_heavy_models=HEAVY_REF,
    )
    with fallback_client(
        light,
        ControlledFallbackProvider(text="ok"),
        settings=settings,
        extra_providers={"open_router": standard},
    ) as client:
        first = _payload("e2e-overflow", [_user("tolong perbaiki typo di README")])
        first.pop("tools")
        overflow = client.post("/v1/messages", json=first)
        continuation = _payload(
            "e2e-overflow",
            [
                _user("tolong perbaiki typo di README"),
                _tool_use(),
                _tool_result(),
            ],
        )
        retried = client.post("/v1/messages", json=continuation)

    assert overflow.status_code == 400
    assert "prompt is too long" in overflow.text
    assert retried.status_code == 200, retried.text
    assert light.stream_models == ["light-model"]
    assert standard.stream_models == ["standard-model"]
