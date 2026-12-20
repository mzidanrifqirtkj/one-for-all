from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.autorouter.auto import select_auto_model
from free_claude_code.autorouter.capability import (
    RequestNeeds,
    make_accepts,
    request_needs,
)
from free_claude_code.autorouter.tiers import TierModels
from free_claude_code.autorouter.turn import TierLock
from free_claude_code.core.model_capabilities import ModelInputModality
from free_claude_code.core.reasoning import ReasoningCapability

TEXT_ONLY = ProviderModelInfo(
    model_id="text",
    supports_thinking=None,
    input_modalities=frozenset({ModelInputModality.TEXT}),
    context_window_tokens=1000,
    max_output_tokens=None,
    reasoning_capability=ReasoningCapability.UNKNOWN,
)
VISION = ProviderModelInfo(
    model_id="vision",
    supports_thinking=None,
    input_modalities=frozenset({ModelInputModality.TEXT, ModelInputModality.IMAGE}),
    context_window_tokens=None,
    max_output_tokens=None,
    reasoning_capability=ReasoningCapability.UNKNOWN,
)


def _lookup(provider_id: str, model_id: str) -> ProviderModelInfo | None:
    del provider_id
    return {"text": TEXT_ONLY, "vision": VISION}.get(model_id)


def test_request_needs_detects_images_and_size() -> None:
    raw: dict[str, object] = {
        "messages": [
            {"role": "user", "content": [{"type": "image", "source": {}}]},
            {"role": "user", "content": "x" * 400},
        ]
    }
    needs = request_needs(raw)
    assert needs.has_images is True
    assert needs.input_tokens >= 100


def test_request_needs_detects_images_inside_tool_results() -> None:
    raw: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "image", "source": {"type": "base64"}},
                            {"type": "text", "text": "screenshot"},
                        ],
                    }
                ],
            }
        ]
    }
    needs = request_needs(raw)
    assert needs.has_images is True


def test_text_only_model_rejected_for_images() -> None:
    accepts = make_accepts(RequestNeeds(has_images=True, input_tokens=10), _lookup)
    assert accepts("p/text") is False
    assert accepts("p/vision") is True


def test_small_context_model_rejected_for_large_input() -> None:
    accepts = make_accepts(RequestNeeds(has_images=False, input_tokens=5000), _lookup)
    assert accepts("p/text") is False


def test_unknown_metadata_is_accepted() -> None:
    accepts = make_accepts(RequestNeeds(has_images=True, input_tokens=10**9), _lookup)
    assert accepts("p/unknown") is True


def test_no_lookup_accepts_everything() -> None:
    accepts = make_accepts(RequestNeeds(has_images=True, input_tokens=10**9), None)
    assert accepts("p/text") is True


def test_selection_skips_text_only_model_for_images() -> None:
    models = TierModels(light=("p/text", "p/vision"), standard=(), heavy=())
    raw: dict[str, object] = {
        "model": "auto",
        "messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}],
    }
    accepts = make_accepts(request_needs(raw), _lookup)
    chosen = select_auto_model(raw, models, TierLock(), accepts=accepts)
    assert chosen == "p/vision"


def test_selection_without_accepts_is_unchanged() -> None:
    models = TierModels(light=("p/text", "p/vision"), standard=(), heavy=())
    raw: dict[str, object] = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert select_auto_model(raw, models, TierLock()) == "p/text"
