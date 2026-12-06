"""Keep secret-looking context away from models that may train on prompts.

Only reason codes leave this module. Matched text is never returned or logged.
"""

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

from free_claude_code.application.errors import InvalidRequestError

from .classify import Tier

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----")),
    (
        "env_secret",
        re.compile(
            r"\b[A-Z][A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD)"
            r"\s*=\s*['\"]?[^\s'\"]{8,}"
        ),
    ),
    (
        "token_prefix",
        re.compile(
            r"\b(?:sk-(?:ant-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|github_pat_[A-Za-z0-9_]{22,}|AKIA[0-9A-Z]{16}"
            r"|xox[bp]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class PrivacyPolicy:
    """``no_train`` holds the only model refs allowed on sensitive requests."""

    no_train: frozenset[str] = frozenset()
    sensitive_mode: bool = False
    block_on_secret: bool = True


def detect_secrets(texts: Iterable[str]) -> tuple[str, ...]:
    """Return sorted reason codes for every secret pattern found in ``texts``."""
    found = {
        code for text in texts for code, pattern in _PATTERNS if pattern.search(text)
    }
    return tuple(sorted(found))


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def outbound_strings(raw: Mapping[str, Any]) -> Iterator[str]:
    """Text the provider will see: messages and system prompt, not tool schemas."""
    yield from _strings(raw.get("messages"))
    yield from _strings(raw.get("system"))


def apply_privacy(
    candidates: tuple[tuple[Tier, str], ...],
    raw: Mapping[str, Any],
    policy: PrivacyPolicy | None,
) -> tuple[tuple[tuple[Tier, str], ...], tuple[str, ...]]:
    """Restrict candidates to ``no_train`` models when the request needs it.

    Returns the filtered candidates and reason codes for the decision log.
    Raises ``InvalidRequestError`` when no eligible model is left and the
    request is blocked.
    """
    if policy is None:
        return candidates, ()
    findings = detect_secrets(outbound_strings(raw))
    if not findings and not policy.sensitive_mode:
        return candidates, ()
    reasons = tuple(f"privacy:{code}" for code in findings) or (
        "privacy:sensitive_mode",
    )
    eligible = tuple(item for item in candidates if item[1] in policy.no_train)
    if eligible:
        return eligible, reasons
    if findings and not policy.block_on_secret and not policy.sensitive_mode:
        logger.warning(
            "AUTO privacy warn: no no_train model; reasons={}", ",".join(reasons)
        )
        return candidates, reasons
    raise InvalidRequestError(
        "auto routing blocked: request needs a no_train model and none is "
        "in the tier. Set AUTO_NO_TRAIN_MODELS."
    )
