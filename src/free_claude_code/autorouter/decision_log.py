"""Append-only JSONL log of ``auto`` routing decisions.

Records hold metadata only: no prompt, response, or tool text.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from free_claude_code.config import paths

from .auto import AutoDecision
from .capability import request_needs


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    ts: str
    session: str
    turn: str
    proposed: str
    locked: str
    served: str
    model: str
    confidence: float
    reasons: tuple[str, ...]
    secondary: bool
    escalations: tuple[str, ...]
    input_tokens: int
    latency_ms: int
    classifier_ms: int = 0


def log_path() -> Path:
    return paths.config_dir_path() / "routing" / "decisions.jsonl"


def append_record(record: DecisionRecord, path: Path | None = None) -> None:
    target = path or log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def record_auto_decision(
    decision: AutoDecision,
    raw: Mapping[str, object],
    *,
    latency_ms: int,
    escalation: str | None = None,
    classifier_ms: int = 0,
) -> None:
    """Persist one decision. Logging failures never fail the request."""
    session = (
        "none"
        if decision.session is None
        else hashlib.sha256(decision.session.encode()).hexdigest()[:12]
    )
    escalations = decision.escalations + ((escalation,) if escalation else ())
    record = DecisionRecord(
        ts=datetime.now(UTC).isoformat(),
        session=session,
        turn=decision.turn,
        proposed=decision.proposed.value,
        locked=decision.locked.value,
        served=decision.served.value,
        model=decision.model,
        confidence=decision.confidence,
        reasons=decision.reasons,
        secondary=decision.secondary,
        escalations=escalations,
        input_tokens=request_needs(raw).input_tokens,
        latency_ms=latency_ms,
        classifier_ms=classifier_ms,
    )
    try:
        append_record(record)
    except OSError as exc:
        logger.warning("AUTO decision log write failed: {}", type(exc).__name__)
