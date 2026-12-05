"""Map auto-routing tiers to configured ``provider/model`` refs."""

from collections.abc import Mapping
from dataclasses import dataclass

from free_claude_code.config.model_refs import split_provider_model_ref

from .classify import Tier

AUTO_MODEL = "auto"

# Used when a tier has no configured models: prefer the next stronger tier.
_FALLBACK_ORDER: Mapping[Tier, tuple[Tier, ...]] = {
    Tier.LIGHT: (Tier.LIGHT, Tier.STANDARD, Tier.HEAVY),
    Tier.STANDARD: (Tier.STANDARD, Tier.HEAVY, Tier.LIGHT),
    Tier.HEAVY: (Tier.HEAVY, Tier.STANDARD),
}


def parse_tier_models(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of ``provider/model`` refs, validating each."""
    if value is None or not value.strip():
        return ()
    refs = tuple(item.strip() for item in value.split(",") if item.strip())
    for ref in refs:
        split_provider_model_ref(ref)
    return refs


@dataclass(frozen=True, slots=True)
class TierModels:
    light: tuple[str, ...]
    standard: tuple[str, ...]
    heavy: tuple[str, ...]

    def for_tier(self, tier: Tier) -> tuple[str, ...]:
        return {Tier.LIGHT: self.light, Tier.STANDARD: self.standard}.get(
            tier, self.heavy
        )

    def candidates(self, tier: Tier) -> tuple[tuple[Tier, str], ...]:
        """Every configured model in try order: ``tier`` first, then fallback tiers."""
        return tuple(
            (candidate, model)
            for candidate in _FALLBACK_ORDER[tier]
            for model in self.for_tier(candidate)
        )

    def pick(self, tier: Tier) -> tuple[Tier, str] | None:
        """First configured primary model at or above ``tier``, else below it."""
        found = self.candidates(tier)
        return found[0] if found else None
