"""Skip models that cannot take a request's images or its context size."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from free_claude_code.application.ports import ModelInfoLookup
from free_claude_code.config.model_refs import split_provider_model_ref

# ponytail: char-based estimate avoids importing core from autorouter.
# Skipped: exact tokenizer counts. Add when a skip misfires on borderline sizes.
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True, slots=True)
class RequestNeeds:
    has_images: bool
    input_tokens: int


def _scan_images(value: object) -> bool:
    """Images can sit at top level or inside a tool_result's content list."""
    if isinstance(value, dict):
        if value.get("type") == "image":
            return True
        return any(_scan_images(item) for item in value.values())
    if isinstance(value, list):
        return any(_scan_images(item) for item in value)
    return False


def request_needs(raw: Mapping[str, Any]) -> RequestNeeds:
    has_images = False
    chars = 0
    messages = raw.get("messages")
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if _scan_images(content):
            has_images = True
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            if isinstance(block, str):
                chars += len(block)
            elif block is not None:
                chars += len(json.dumps(block, default=str))
    chars += len(
        json.dumps(
            {"tools": raw.get("tools"), "system": raw.get("system")}, default=str
        )
    )
    return RequestNeeds(has_images, chars // _CHARS_PER_TOKEN)


def make_accepts(
    needs: RequestNeeds, lookup: ModelInfoLookup | None
) -> Callable[[str], bool]:
    """Unknown metadata counts as capable, so nothing is skipped silently."""

    def accepts(model_ref: str) -> bool:
        if lookup is None:
            return True
        provider_id, model_id = split_provider_model_ref(model_ref)
        info = lookup(provider_id, model_id)
        if info is None:
            return True
        modalities = info.input_modalities
        if needs.has_images and modalities is not None and "image" not in modalities:
            return False
        window = info.context_window_tokens
        return window is None or needs.input_tokens <= window

    return accepts
