import yaml

from free_claude_code.autorouter.classify import (
    Decision,
    Tier,
    Weights,
    build_context,
    classify,
)

DATASET = "tests/data/routing_cases.yaml"
MIN_EXACT = 0.80
MAX_HEAVY_AS_LIGHT = 0.05


def _decide(text: str, *, has_tools: bool = False) -> Decision:
    return classify(build_context(text, has_tools=has_tools))


def test_short_simple_prompt_is_light() -> None:
    assert _decide("halo, apa itu 2+2").tier is Tier.LIGHT


def test_light_prompt_with_tools_is_standard() -> None:
    assert _decide("halo", has_tools=True).tier is Tier.STANDARD


def test_heavy_keyword_wins_over_light_keyword() -> None:
    decision = _decide("jelaskan dan refactor auth middleware")
    assert decision.tier is Tier.HEAVY
    assert "heavy_keyword" in decision.reasons


def test_long_text_and_many_code_blocks_are_heavy() -> None:
    assert _decide("x" * 1600).tier is Tier.HEAVY
    assert _decide("```py\nx=1\n```\n" * 4).tier is Tier.HEAVY


def test_single_code_fence_is_standard() -> None:
    assert _decide("```py\nx=1\n```").tier is Tier.STANDARD


def test_explicit_override_wins() -> None:
    assert _decide("halo #heavy").tier is Tier.HEAVY
    assert _decide("refactor semua #light").tier is Tier.LIGHT


def test_low_confidence_is_standard_with_second_opinion() -> None:
    decision = _decide("tambahkan tombol simpan di halaman profil")
    assert decision.tier is Tier.STANDARD
    assert decision.needs_second_opinion


def test_weights_are_configurable() -> None:
    ctx = build_context("refactor auth")
    assert classify(ctx).tier is Tier.HEAVY
    assert classify(ctx, Weights(heavy_threshold=5)).tier is Tier.STANDARD


def test_accuracy_on_golden_dataset() -> None:
    with open(DATASET, encoding="utf-8") as handle:
        cases: list[dict[str, str]] = yaml.safe_load(handle)
    misses: list[str] = []
    exact = 0
    heavy_total = heavy_as_light = 0
    for case in cases:
        expected = Tier(case["tier"])
        got = _decide(case["text"]).tier
        if got is expected:
            exact += 1
        else:
            misses.append(f"{case['id']}: expected {expected} got {got}")
        if expected is Tier.HEAVY:
            heavy_total += 1
            heavy_as_light += got is Tier.LIGHT
    print(f"\nrouting accuracy: {exact}/{len(cases)} = {exact / len(cases):.1%}")
    print(f"HEAVY classified LIGHT: {heavy_as_light}/{heavy_total}")
    for miss in misses:
        print(f"  miss {miss}")
    assert exact / len(cases) >= MIN_EXACT
    assert heavy_as_light / heavy_total <= MAX_HEAVY_AS_LIGHT
