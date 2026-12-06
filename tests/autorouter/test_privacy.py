import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.autorouter.auto import route_auto
from free_claude_code.autorouter.classify import Tier
from free_claude_code.autorouter.privacy import (
    PrivacyPolicy,
    apply_privacy,
    detect_secrets,
)
from free_claude_code.autorouter.tiers import TierModels
from free_claude_code.autorouter.turn import TierLock

PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----"


@pytest.mark.parametrize(
    "text",
    [
        PEM,
        "DATABASE_PASSWORD=hunter2hunter2",
        "export STRIPE_SECRET_KEY='sk_live_abcdef12345'",
        "token sk-ant-api03-abcdefghijklmnopqrstuvwxyz",
        "ghp_" + "a" * 36,
        "AKIAABCDEFGHIJKLMNOP",
    ],
)
def test_detects_secret_true_positives(text: str) -> None:
    assert detect_secrets([text]) != ()


@pytest.mark.parametrize(
    "text",
    [
        "Please rename the variable token_count to n.",
        "PATH=/usr/bin",
        "API_KEY=short",
        "version 1.2.3 released",
        "the key is in the config file",
    ],
)
def test_detects_no_false_positive_on_plain_text(text: str) -> None:
    assert detect_secrets([text]) == ()


def test_reason_codes_never_contain_matched_text() -> None:
    reasons = detect_secrets([PEM])
    assert all("BEGIN" not in code and "hunter2" not in code for code in reasons)


FREE = ((Tier.LIGHT, "free/a"), (Tier.LIGHT, "safe/b"))
SECRET_RAW: dict[str, object] = {
    "messages": [{"role": "user", "content": "fix DATABASE_PASSWORD=hunter2hunter2"}]
}
CLEAN_RAW: dict[str, object] = {"messages": [{"role": "user", "content": "hi"}]}


def test_no_policy_leaves_candidates_unchanged() -> None:
    assert apply_privacy(FREE, SECRET_RAW, None) == (FREE, ())


def test_clean_request_not_filtered() -> None:
    policy = PrivacyPolicy(no_train=frozenset({"safe/b"}))
    assert apply_privacy(FREE, CLEAN_RAW, policy) == (FREE, ())


def test_secret_keeps_only_no_train_models() -> None:
    policy = PrivacyPolicy(no_train=frozenset({"safe/b"}))
    candidates, reasons = apply_privacy(FREE, SECRET_RAW, policy)
    assert candidates == ((Tier.LIGHT, "safe/b"),)
    assert reasons == ("privacy:env_secret",)


def test_secret_blocks_when_no_no_train_model() -> None:
    with pytest.raises(InvalidRequestError):
        apply_privacy(FREE, SECRET_RAW, PrivacyPolicy(block_on_secret=True))


def test_secret_warns_when_configured() -> None:
    policy = PrivacyPolicy(block_on_secret=False)
    candidates, reasons = apply_privacy(FREE, SECRET_RAW, policy)
    assert candidates == FREE
    assert reasons == ("privacy:env_secret",)


def test_sensitive_mode_filters_clean_requests() -> None:
    policy = PrivacyPolicy(no_train=frozenset({"safe/b"}), sensitive_mode=True)
    candidates, reasons = apply_privacy(FREE, CLEAN_RAW, policy)
    assert candidates == ((Tier.LIGHT, "safe/b"),)
    assert reasons == ("privacy:sensitive_mode",)


def test_sensitive_mode_blocks_without_no_train_model() -> None:
    with pytest.raises(InvalidRequestError):
        apply_privacy(FREE, CLEAN_RAW, PrivacyPolicy(sensitive_mode=True))


def test_route_auto_sends_secret_to_no_train_model_first_in_tier() -> None:
    models = TierModels(
        light=("free/a", "safe/b"), standard=("std/x",), heavy=("heavy/y",)
    )
    policy = PrivacyPolicy(no_train=frozenset({"safe/b"}))
    decision = route_auto(
        SECRET_RAW,
        models,
        TierLock(),
        privacy=policy,
    )
    assert decision.model == "safe/b"
    assert "privacy:env_secret" in decision.reasons
