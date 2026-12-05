import pytest

from free_claude_code.autorouter.classify import Tier, classify


@pytest.mark.parametrize(
    "text",
    ["halo, apa itu 2+2", "translate this to English", "thanks!"],
)
def test_short_simple_prompt_is_light(text: str) -> None:
    assert classify(text).tier is Tier.LIGHT


def test_light_prompt_with_tools_is_standard() -> None:
    assert classify("halo", has_tools=True).tier is Tier.STANDARD


@pytest.mark.parametrize(
    "text",
    [
        "refactor the auth middleware",
        "tolong analisis root cause bug ini",
        "```py\nx=1\n```\n```py\ny=2\n```",
        "x" * 1600,
    ],
)
def test_heavy_signal_wins_over_length(text: str) -> None:
    result = classify(text)
    assert result.tier is Tier.HEAVY
    assert result.signals


def test_ordinary_prompt_is_standard_without_signals() -> None:
    result = classify("tambahkan tombol simpan di halaman profil")
    assert result.tier is Tier.STANDARD
    assert result.signals == ()


def test_single_code_fence_does_not_trigger_heavy() -> None:
    assert classify("```py\nx=1\n```").tier is Tier.STANDARD
