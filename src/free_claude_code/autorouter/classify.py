import re
from dataclasses import dataclass
from enum import StrEnum


class Tier(StrEnum):
    LIGHT = "light"
    STANDARD = "standard"
    HEAVY = "heavy"


@dataclass(frozen=True, slots=True)
class Classification:
    tier: Tier
    signals: tuple[str, ...]


_HEAVY_KEYWORDS = re.compile(
    r"\b(refactor\w*|architect\w*|design|debug\w*|race condition|deadlock|"
    r"security|vulnerab\w*|migrat\w*|root cause|optimi[sz]\w*|"
    r"rancang\w*|arsitektur|desain|analisis|analisa|optimasi|keamanan|celah)\b",
    re.IGNORECASE,
)
_LIGHT_OPENERS = re.compile(
    r"^\s*(halo|hai|hi|hello|thanks|terima kasih|makasih|apa itu|what is|"
    r"translate|terjemah\w*)\b",
    re.IGNORECASE,
)
# Each block has an opening and a closing fence; four fences means two blocks.
_CODE_FENCE = re.compile(r"^\s*```", re.MULTILINE)

_HEAVY_CHARS = 1500
_LIGHT_CHARS = 120


def classify(text: str, *, has_tools: bool = False) -> Classification:
    """Pick a tier from the latest human text. Pure: never logs the text.

    Under-routing costs more than over-routing, so any heavy signal wins.
    Tool use means agentic work, so it never drops below STANDARD.
    """
    signals: list[str] = []
    if _HEAVY_KEYWORDS.search(text):
        signals.append("heavy_keyword")
    if len(text) > _HEAVY_CHARS:
        signals.append("long_text")
    if len(_CODE_FENCE.findall(text)) >= 4:
        signals.append("code_block")
    if signals:
        return Classification(Tier.HEAVY, tuple(signals))

    if not has_tools and len(text) <= _LIGHT_CHARS and _LIGHT_OPENERS.search(text):
        return Classification(Tier.LIGHT, ("short_simple",))
    return Classification(Tier.STANDARD, ())
