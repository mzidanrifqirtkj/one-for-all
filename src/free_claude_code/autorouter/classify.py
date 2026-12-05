"""Heuristic tier classifier for auto routing.

Pure and deterministic: no network, no global state, never logs prompt text.
Under-routing (hard task to a weak model) costs more than over-routing, so a
heavy signal always wins over light ones.
"""

import re
from dataclasses import dataclass
from enum import StrEnum


class Tier(StrEnum):
    LIGHT = "light"
    STANDARD = "standard"
    HEAVY = "heavy"


@dataclass(frozen=True, slots=True)
class TurnContext:
    text: str
    message_count: int = 1
    has_tools: bool = False
    code_blocks: int = 0
    code_chars: int = 0
    has_stack_trace: bool = False
    file_count: int = 0
    estimated_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Decision:
    tier: Tier
    confidence: float
    reasons: tuple[str, ...]
    needs_second_opinion: bool


# (regex, points). Each pattern scores once per prompt. Indonesian and English.
DEFAULT_HEAVY_KEYWORDS: tuple[tuple[str, int], ...] = (
    (r"refactor\w*", 2),
    (r"arsitektur|architect\w*", 2),
    (r"race condition|deadlock|root cause|intermittent|kadang lulus", 2),
    (r"security|keamanan|celah|vulnerab\w*", 2),
    (r"migrat\w*|migrasi", 2),
    (r"multi-tenant|monolith|microservices?|roadmap|trade-?offs?|restructur\w*", 2),
    (r"design|desain|rancang\w*|merancang|analy[sz]\w*|analisis|analisa", 1),
    (r"optimi[sz]\w*|optimasi|performa|performance|investigasi|investigate|audit", 1),
    (r"dampak|impact|caching|multi-step|bertahap|langkah-langkah|milestones?", 1),
    (r"rencana|plan", 1),
)
DEFAULT_LIGHT_KEYWORDS: tuple[tuple[str, int], ...] = (
    (r"rename\w*|ganti nama|ganti teks|ubah teks|typo\w*|rapikan|indentasi", 1),
    (r"format (?:the|this|ini|kode|code|file|ulang)", 1),
    (r"commit message|summari[sz]\w*|ringkas\w*|translat\w*|terjemah\w*", 1),
    (r"bahasa inggris|grep|cari|tampilkan|sort|hapus import", 1),
    (r"apa itu|apa bedanya|what is|what does|explain|jelaskan", 1),
    (r"halo|hai|hi|hello|thanks|terima kasih|makasih", 1),
)
_STACK_TRACE = re.compile(
    r"Traceback \(most recent call last\)|\b\w*(?:Error|Exception):|^\s*at \S+ \(.+:\d+",
    re.MULTILINE,
)
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_FILE = re.compile(
    r"[\w./-]+\.(?:py|tsx?|jsx?|go|rs|java|kt|rb|php|cs|cpp|c|h|md|ya?ml|json|toml|sql|sh)\b"
)
_CHARS_PER_TOKEN = 4


@dataclass(frozen=True, slots=True)
class Weights:
    heavy_keywords: tuple[tuple[str, int], ...] = DEFAULT_HEAVY_KEYWORDS
    light_keywords: tuple[tuple[str, int], ...] = DEFAULT_LIGHT_KEYWORDS
    heavy_threshold: int = 2
    structure_points: int = 2
    long_text_tokens: int = 375
    long_code_chars: int = 1500
    code_blocks_heavy: int = 4
    many_files: int = 4
    long_session_messages: int = 30
    light_max_chars: int = 200
    min_confidence: float = 0.6
    override_light: str = "#light"
    override_heavy: str = "#heavy"


DEFAULT_WEIGHTS = Weights()


def build_context(
    text: str, *, message_count: int = 1, has_tools: bool = False
) -> TurnContext:
    fences = [match.group(0) for match in _FENCE.finditer(text)]
    return TurnContext(
        text=text,
        message_count=message_count,
        has_tools=has_tools,
        code_blocks=len(fences),
        code_chars=sum(len(block) for block in fences),
        has_stack_trace=bool(_STACK_TRACE.search(text)),
        file_count=len({match.group(0) for match in _FILE.finditer(text)}),
        estimated_tokens=-(-len(text) // _CHARS_PER_TOKEN),
    )


def _points(text: str, keywords: tuple[tuple[str, int], ...]) -> int:
    return sum(
        points
        for pattern, points in keywords
        if re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE)
    )


def _decide(
    tier: Tier, confidence: float, reasons: list[str], weights: Weights
) -> Decision:
    return Decision(
        tier=tier,
        confidence=min(confidence, 1.0),
        reasons=tuple(reasons) or ("no_signal",),
        needs_second_opinion=confidence < weights.min_confidence,
    )


def classify(ctx: TurnContext, weights: Weights = DEFAULT_WEIGHTS) -> Decision:
    lowered = ctx.text.lower()
    if weights.override_heavy in lowered:
        return Decision(Tier.HEAVY, 1.0, ("override_heavy",), False)
    if weights.override_light in lowered:
        return Decision(Tier.LIGHT, 1.0, ("override_light",), False)

    heavy = _points(ctx.text, weights.heavy_keywords)
    light = _points(ctx.text, weights.light_keywords)
    reasons: list[str] = []
    if heavy:
        reasons.append("heavy_keyword")
    if light:
        reasons.append("light_keyword")

    if ctx.code_blocks >= weights.code_blocks_heavy or (
        ctx.code_chars > weights.long_code_chars
    ):
        heavy += weights.structure_points
        reasons.append("big_code")
    if ctx.file_count >= weights.many_files:
        heavy += weights.structure_points
        reasons.append("many_files")
    if ctx.estimated_tokens > weights.long_text_tokens:
        heavy += weights.structure_points
        reasons.append("long_text")
    if ctx.message_count >= weights.long_session_messages:
        heavy += 1
        reasons.append("long_session")

    if heavy >= weights.heavy_threshold:
        return _decide(Tier.HEAVY, 0.5 + 0.1 * heavy, reasons, weights)

    # Tools, stack traces and code mean real work: never below STANDARD.
    floors = [
        reason
        for reason, present in (
            ("tools", ctx.has_tools),
            ("stack_trace", ctx.has_stack_trace),
            ("code_block", ctx.code_blocks > 0),
        )
        if present
    ]
    if light and not floors and len(ctx.text) <= weights.light_max_chars:
        return _decide(Tier.LIGHT, 0.5 + 0.1 * light, reasons, weights)
    if floors:
        return _decide(Tier.STANDARD, 0.8, reasons + floors, weights)
    # No clear signal: STANDARD, flagged for the optional second opinion.
    return _decide(Tier.STANDARD, 0.5, reasons, weights)
