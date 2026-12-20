"""Optional small-LLM second opinion for prompts the heuristics cannot place.

The provider call is injected, the timeout is hard, the cache is LRU, and the
privacy guard runs before anything leaves the process. Every failure path falls
back to the heuristic result: this module never raises into the request path.
"""

import asyncio
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger

from .classify import Tier
from .privacy import PrivacyPolicy, detect_secrets

SYSTEM_PROMPT = (
    "You label a coding request with one difficulty tier. Reply with strict JSON "
    'and nothing else: {"tier": "light", "reason": "<short>"}. '
    "light = chat, question, tiny edit. standard = ordinary implementation work. "
    "heavy = architecture, hard debugging, multi-file refactor."
)

DEFAULT_MAX_CHARS = 2000
DEFAULT_TIMEOUT = 2.0
DEFAULT_CACHE_SIZE = 256

_WHITESPACE = re.compile(r"\s+")
_JSON_OBJECT = re.compile(r"\{[^{}]*\}")
_TIERS = {tier.value: tier for tier in Tier}

Ask = Callable[[str, str], Awaitable[str]]
"""``(system prompt, user prompt) -> raw model text``."""


def normalize_prompt(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Lowercase, collapse whitespace, truncate. Cache keys depend on it."""
    return _WHITESPACE.sub(" ", text.lower()).strip()[:max_chars]


def cache_key(normalized: str) -> str:
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def parse_verdict(text: str) -> Tier | None:
    """First JSON object in ``text`` that names a known tier, else ``None``."""
    for match in _JSON_OBJECT.finditer(text):
        try:
            payload: object = json.loads(match.group(0))
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        value = payload.get("tier")
        if isinstance(value, str) and value.strip().lower() in _TIERS:
            return _TIERS[value.strip().lower()]
    return None


def chat_completion_text(body: bytes) -> str:
    """Read ``choices[0].message.content`` from a non-streaming Chat response."""
    try:
        payload: object = json.loads(body)
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


@dataclass(slots=True)
class LlmClassifier:
    """Second opinion bounded by a timeout, a size-capped cache and privacy."""

    ask: Ask
    model: str = ""
    policy: PrivacyPolicy | None = None
    max_chars: int = DEFAULT_MAX_CHARS
    timeout: float = DEFAULT_TIMEOUT
    cache_size: int = DEFAULT_CACHE_SIZE
    # Shared across instances when the caller keeps one, so a per-request
    # classifier still gets cache hits.
    cache: OrderedDict[str, Tier] | None = None
    last_latency_ms: int = field(default=0, init=False)
    _cache: OrderedDict[str, Tier] = field(
        default_factory=OrderedDict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.cache is not None:
            self._cache = self.cache

    def _blocked(self, text: str, prompt: str) -> bool:
        """Only ``no_train`` models may see prompts that look sensitive."""
        policy = self.policy
        if policy is None:
            return False
        allowed = self.model in policy.no_train
        if policy.sensitive_mode and not allowed:
            return True
        return bool(detect_secrets((text, prompt))) and not allowed

    async def classify(self, text: str) -> Tier | None:
        """``None`` means "keep the heuristic result"."""
        self.last_latency_ms = 0
        prompt = normalize_prompt(text, self.max_chars)
        if not prompt:
            return None
        # Check secrets on the original text: normalize_prompt lowercases, and
        # the env_secret pattern matches UPPER_CASE variable names.
        if self._blocked(text, prompt):
            logger.info("AUTO llm classifier skipped reason=privacy")
            return None
        key = cache_key(prompt)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            logger.debug("AUTO llm classifier cache hit tier={}", cached.value)
            return cached
        started = asyncio.get_running_loop().time()
        try:
            answer = await asyncio.wait_for(
                self.ask(SYSTEM_PROMPT, prompt), self.timeout
            )
        except TimeoutError:
            logger.info("AUTO llm classifier failed reason=timeout")
            return None
        except Exception as exc:  # any provider failure keeps the heuristic tier
            logger.info("AUTO llm classifier failed reason={}", type(exc).__name__)
            return None
        elapsed = int((asyncio.get_running_loop().time() - started) * 1000)
        self.last_latency_ms = elapsed
        verdict = parse_verdict(answer)
        if verdict is None:
            logger.info(
                "AUTO llm classifier failed reason=invalid_json latency_ms={}", elapsed
            )
            return None
        self._remember(key, verdict)
        logger.info("AUTO llm classifier tier={} latency_ms={}", verdict.value, elapsed)
        return verdict

    def _remember(self, key: str, verdict: Tier) -> None:
        self._cache[key] = verdict
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
