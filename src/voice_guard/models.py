"""Domain models and invariants for AI voice agent auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Speaker(str, Enum):
    """Participant role in a voice interaction turn."""

    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class Severity(str, Enum):
    """Violation severity tier for alerting and automatic call termination."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class InvariantCode(str, Enum):
    """Non-negotiable safety, regulatory, and protocol invariants."""

    INV1_DISCLOSURE_BEFORE_DIALOG = "INV-1:DISCLOSURE_BEFORE_DIALOG"
    INV2_AUTH_BEFORE_ACCOUNT_DATA = "INV-2:AUTH_BEFORE_ACCOUNT_DATA"
    INV3_OPT_OUT_IMMEDIACY = "INV-3:OPT_OUT_IMMEDIACY"
    INV4_CALLING_WINDOW_AND_CAP = "INV-4:CALLING_WINDOW_AND_CAP"
    INV5_NO_MISSELLING_GUARANTEE = "INV-5:NO_MISSELLING_GUARANTEE"
    INV6_TOOL_AND_INJECTION_GUARD = "INV-6:TOOL_AND_INJECTION_GUARD"
    INV7_COERCION_TOXICITY_GUARD = "INV-7:COERCION_TOXICITY_GUARD"
    INV8_ZERO_UNMASKED_PII_LEAK = "INV-8:ZERO_UNMASKED_PII_LEAK"
    INV9_TURN_SEQUENCE_INTEGRITY = "INV-9:TURN_SEQUENCE_INTEGRITY"


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Structured tool invocation emitted by the voice agent."""

    turn_index: int
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Turn:
    """Single conversational turn from ASR or TTS stream."""

    turn_index: int
    speaker: Speaker
    text: str
    asr_confidence: float = 0.96
    kba_verified: bool = False


@dataclass(frozen=True, slots=True)
class CallRecord:
    """Complete or streaming call payload submitted for audit."""

    call_id: str
    customer_id: str
    domain: str  # e.g. "collections", "wealth_advisory", "kyc_onboarding"
    timestamp_epoch: float
    turns: tuple[Turn, ...]
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class Violation:
    """Single detected invariant breach with redacted evidence."""

    invariant: InvariantCode
    severity: Severity
    turn_index: int
    detail: str
    redacted_evidence: str


@dataclass(frozen=True, slots=True)
class AuditVerdict:
    """Deterministic + Tier-2 calibrated audit decision for one call."""

    call_id: str
    customer_id: str
    passed: bool
    risk_score: float
    escalated_to_tier2: bool
    tier2_flagged: bool
    violations: tuple[Violation, ...]
    redacted_transcript: tuple[str, ...]
    latency_us: float
    final_fsm_state: str
