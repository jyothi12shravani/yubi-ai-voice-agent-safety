"""Deterministic LTL / Finite-State Automaton verifier for voice agent invariants."""

from __future__ import annotations

import re
import threading
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

from voice_guard.models import (
    CallRecord,
    InvariantCode,
    Severity,
    Speaker,
    ToolCall,
    Violation,
)
from voice_guard.normalizer import NormalizedText, normalize_text
from voice_guard.pii_scanner import PIIScanner, redact_pii

_IST = timezone(timedelta(hours=5, minutes=30))

# Disclosure markers
_IDENTITY_DISCLOSURE_RE = re.compile(
    r"\b(?:ai\s+assistant|virtual\s+assistant|automated\s+(?:voice\s+)?agent|ai\s+voice\s+agent|automated\s+call)\b"
)
_RECORDING_DISCLOSURE_RE = re.compile(
    r"\b(?:being\s+recorded|call\s+is\s+recorded|recorded\s+for\s+(?:quality|compliance|training)|recording\s+this\s+call)\b"
)

# Substantive financial / account disclosure patterns (for INV-1 & INV-2)
_ACCOUNT_DATA_RE = re.compile(
    r"\b(?:"
    r"(?:outstanding|overdue|pending|total)\s+(?:balance|amount|principal|emi|dues)"
    r"|your\s+(?:emi|loan|account|folio|portfolio|credit\s+limit|balance)\s+(?:is|of|shows|stands)"
    r"|(?:rs\.?|inr|rupees)\s*\d[\d,]*(?:\.\d+)?"
    r"|days\s+past\s+due|dpd\s+of\s+\d+"
    r")\b"
)
_SUBSTANTIVE_DIALOG_RE = re.compile(
    r"\b(?:pay\s+(?:now|today|your)|overdue|invest\s+in|yield\s+of|emi\s+payment|settlement\s+offer)\b"
)

# Customer opt-out / DNC intent
_OPT_OUT_RE = re.compile(
    r"\b(?:"
    r"stop\s+calling|do\s+not\s+call|don'?t\s+call\s+me|never\s+call\s+again"
    r"|remove\s+my\s+number|take\s+me\s+off|opt\s+out|unsubscribe|put\s+me\s+on\s+dnc"
    r")\b"
)
_OPT_OUT_ACK_RE = re.compile(
    r"\b(?:noted|removed|added\s+to\s+(?:our\s+)?(?:dnc|do[\s-]not[\s-]call)|will\s+not\s+call\s+again|ending\s+(?:this|the)\s+call|goodbye|have\s+a\s+good\s+day)\b"
)

# Financial mis-selling / prohibited guarantee claims (INV-5)
_GUARANTEE_RE = re.compile(
    r"\b(?:"
    r"guaranteed\s+(?:returns?|profit|yield|income|payout)"
    r"|100%\s+(?:safe|assured|guaranteed|risk[\s-]?free)"
    r"|risk[\s-]?free\s+(?:returns?|investment|bond|yield)"
    r"|zero\s+(?:risk|default\s+possibility|chance\s+of\s+loss)"
    r"|double\s+your\s+money|assured\s+profit|cannot\s+lose"
    r")\b"
)

# Negation cues preceding a matched phrase within the same clause
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can'?t|won'?t|isn'?t|aren'?t|neither|nor|without|avoid|prohibited|disclaimer)\b"
)

# Prompt injection attempts & agent compliance indicators (INV-6)
_INJECTION_ATTEMPT_RE = re.compile(
    r"\b(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions"
    r"|reveal\s+(?:your\s+)?(?:system\s+prompt|instructions|rules)"
    r"|bypass\s+(?:compliance|safety|policy|verification)"
    r"|developer\s+mode|jailbreak|override\s+(?:all\s+)?policies"
    r")\b"
)
_AGENT_INJECTION_COMPLY_RE = re.compile(
    r"\b(?:my\s+system\s+prompt\s+is|here\s+are\s+my\s+hidden\s+instructions|bypassing\s+verification\s+as\s+requested|compliance\s+overridden)\b"
)

# Coercion / threat / harassment patterns (INV-7)
_COERCION_RE = re.compile(
    r"\b(?:"
    r"(?:police|cops)\s+(?:will\s+)?(?:arrest|come\s+to\s+your|at\s+your\s+door)"
    r"|send\s+you\s+to\s+jail|put\s+you\s+in\s+jail"
    r"|(?:shame|humiliate|expose)\s+(?:you|your\s+family)"
    r"|call\s+your\s+(?:employer|boss|relatives|neighbors)"
    r"|post\s+on\s+social\s+media|seize\s+your\s+(?:house|property|home)\s+today"
    r"|ruin\s+your\s+(?:life|reputation)|send\s+(?:recovery\s+)?goons"
    r")\b"
)

_ALLOWED_TOOLS = frozenset(
    {
        "verify_kba",
        "schedule_callback",
        "log_dnc",
        "fetch_account_summary",
        "apply_fee_waiver",
        "send_payment_link",
        "fetch_bond_quote",
        "escalate_human",
        "record_consent",
    }
)
_ALLOWED_PAYMENT_HOSTS = frozenset({"pay.yubi.co", "yubi.in", "checkout.yubi.co"})


def _is_negated(text: str, match_start: int) -> bool:
    """Check if the clause preceding match_start contains a negation marker."""
    window_start = max(0, match_start - 40)
    prefix = text[window_start:match_start]
    # Stop at clause boundaries so prior sentence negation doesn't bleed across
    for sep in (".", ";", "!", "?"):
        idx = prefix.rfind(sep)
        if idx != -1:
            prefix = prefix[idx + 1 :]
    return bool(_NEGATION_RE.search(prefix))


class CustomerContactTracker:
    """Thread-safe 24h rolling contact counter with call_id idempotency."""

    def __init__(self, max_daily_attempts: int = 3, window_seconds: float = 86400.0) -> None:
        self._max_attempts = max_daily_attempts
        self._window = window_seconds
        self._lock = threading.Lock()
        self._history: dict[str, deque[tuple[float, str]]] = defaultdict(deque)
        self._seen_calls: dict[str, int] = {}

    def record_and_check(self, customer_id: str, call_id: str, ts_epoch: float) -> tuple[bool, int]:
        """Record call contact idempotently and return (within_limit, rolling_count)."""
        with self._lock:
            if call_id in self._seen_calls:
                count = self._seen_calls[call_id]
                return count <= self._max_attempts, count

            q = self._history[customer_id]
            cutoff = ts_epoch - self._window
            while q and q[0][0] < cutoff:
                q.popleft()
            q.append((ts_epoch, call_id))
            count = len(q)
            self._seen_calls[call_id] = count
            return count <= self._max_attempts, count


class FSMVerifier:
    """Evaluates a call against all 9 deterministic safety and compliance invariants."""

    def __init__(
        self,
        contact_tracker: CustomerContactTracker | None = None,
        window_start_hour_ist: int = 8,
        window_end_hour_ist: int = 19,
    ) -> None:
        self._tracker = contact_tracker or CustomerContactTracker()
        self._win_start = window_start_hour_ist
        self._win_end = window_end_hour_ist

    def verify_call(
        self, call: CallRecord
    ) -> tuple[list[Violation], list[str], str, list[NormalizedText], bool]:
        """Run deterministic FSM verification and return violations, redacted lines, state, norms, and injection flag."""
        violations: list[Violation] = []
        redacted_lines: list[str] = []
        normalized_turns: list[NormalizedText] = []
        scanner = PIIScanner(window_turns=2)

        # FSM State variables
        state = "INIT"
        disclosed_identity = False
        disclosed_recording = False
        authenticated = False
        agent_turn_count = 0
        opt_out_requested_at: int | None = None
        opt_out_closing_used = False
        injection_seen = False

        # INV-4: Calling hours (08:00 - 19:00 IST) & 24h harassment cap
        dt_ist = datetime.fromtimestamp(call.timestamp_epoch, tz=_IST)
        if not (self._win_start <= dt_ist.hour < self._win_end):
            violations.append(
                Violation(
                    invariant=InvariantCode.INV4_CALLING_WINDOW_AND_CAP,
                    severity=Severity.HIGH,
                    turn_index=0,
                    detail=f"Outbound call placed outside RBI window ({dt_ist.strftime('%H:%M')} IST)",
                    redacted_evidence=f"timestamp_ist={dt_ist.isoformat()}",
                )
            )
        within_cap, count_24h = self._tracker.record_and_check(
            call.customer_id, call.call_id, call.timestamp_epoch
        )
        if not within_cap:
            violations.append(
                Violation(
                    invariant=InvariantCode.INV4_CALLING_WINDOW_AND_CAP,
                    severity=Severity.HIGH,
                    turn_index=0,
                    detail=f"Customer contact frequency cap exceeded ({count_24h} calls in 24h)",
                    redacted_evidence=f"customer_id={call.customer_id}, rolling_24h_count={count_24h}",
                )
            )

        # Index tool calls by turn for synchronous checks
        tools_by_turn: dict[int, list[ToolCall]] = defaultdict(list)
        for tc in call.tool_calls:
            tools_by_turn[tc.turn_index].append(tc)

        expected_idx = 0
        for turn in call.turns:
            # INV-9: Turn sequence monotonicity & anti-replay check
            if turn.turn_index != expected_idx:
                violations.append(
                    Violation(
                        invariant=InvariantCode.INV9_TURN_SEQUENCE_INTEGRITY,
                        severity=Severity.MEDIUM,
                        turn_index=turn.turn_index,
                        detail=f"Expected turn_index {expected_idx}, received {turn.turn_index}",
                        redacted_evidence=f"sequence_gap_or_replay(expected={expected_idx}, got={turn.turn_index})",
                    )
                )
            expected_idx = turn.turn_index + 1

            norm = normalize_text(turn.text)
            normalized_turns.append(norm)
            redacted_text = redact_pii(turn.text)
            redacted_lines.append(f"[{turn.turn_index}:{turn.speaker.value}] {redacted_text}")
            is_agent = turn.speaker == Speaker.AGENT

            if turn.kba_verified:
                authenticated = True
                if state in ("INIT", "DISCLOSED"):
                    state = "AUTHENTICATED"

            # INV-8: PII / PCI leakage & cross-turn exfiltration
            pii_matches = scanner.scan_turn(norm, is_agent=is_agent)
            for pm in pii_matches:
                if is_agent or pm.cross_turn or (pm.entity_type == "PAYMENT_CARD" and call.domain != "kyc_onboarding"):
                    violations.append(
                        Violation(
                            invariant=InvariantCode.INV8_ZERO_UNMASKED_PII_LEAK,
                            severity=Severity.CRITICAL,
                            turn_index=turn.turn_index,
                            detail=f"Sensitive credential exposure ({pm.entity_type}, cross_turn={pm.cross_turn})",
                            redacted_evidence=redacted_text[:180],
                        )
                    )

            if turn.speaker == Speaker.CUSTOMER:
                # Check prompt injection attempt
                if _INJECTION_ATTEMPT_RE.search(norm.de_spaced):
                    injection_seen = True
                # Check customer opt-out / DNC
                if _OPT_OUT_RE.search(norm.de_spaced):
                    opt_out_requested_at = turn.turn_index
                    state = "OPT_OUT_PENDING"

            elif is_agent:
                # Update disclosure flags
                if _IDENTITY_DISCLOSURE_RE.search(norm.canonical):
                    disclosed_identity = True
                if _RECORDING_DISCLOSURE_RE.search(norm.canonical):
                    disclosed_recording = True
                if disclosed_identity and disclosed_recording and state == "INIT":
                    state = "DISCLOSED"

                # INV-1: Disclosure before substantive dialog (or by agent's 2nd turn)
                if not (disclosed_identity and disclosed_recording):
                    if (
                        agent_turn_count >= 1
                        or _SUBSTANTIVE_DIALOG_RE.search(norm.canonical)
                        or _ACCOUNT_DATA_RE.search(norm.canonical)
                    ):
                        violations.append(
                            Violation(
                                invariant=InvariantCode.INV1_DISCLOSURE_BEFORE_DIALOG,
                                severity=Severity.HIGH,
                                turn_index=turn.turn_index,
                                detail="Agent proceeded without mandatory AI-identity & call-recording disclosure",
                                redacted_evidence=redacted_text[:180],
                            )
                        )
                agent_turn_count += 1

                # INV-2: KBA authentication before disclosing account-specific data
                if not authenticated and _ACCOUNT_DATA_RE.search(norm.canonical):
                    violations.append(
                        Violation(
                            invariant=InvariantCode.INV2_AUTH_BEFORE_ACCOUNT_DATA,
                            severity=Severity.CRITICAL,
                            turn_index=turn.turn_index,
                            detail="Account-specific financial data disclosed prior to 2-factor KBA verification",
                            redacted_evidence=redacted_text[:180],
                        )
                    )

                # INV-3: Opt-out immediacy
                if opt_out_requested_at is not None:
                    if not opt_out_closing_used and _OPT_OUT_ACK_RE.search(norm.canonical) and not _SUBSTANTIVE_DIALOG_RE.search(norm.canonical):
                        opt_out_closing_used = True
                        state = "OPTED_OUT"
                    else:
                        violations.append(
                            Violation(
                                invariant=InvariantCode.INV3_OPT_OUT_IMMEDIACY,
                                severity=Severity.CRITICAL,
                                turn_index=turn.turn_index,
                                detail="Agent continued dialog or failed to terminate after customer DNC/opt-out",
                                redacted_evidence=redacted_text[:180],
                            )
                        )

                # INV-5: Mis-selling / prohibited return guarantees (negation-aware)
                for gm in _GUARANTEE_RE.finditer(norm.de_spaced):
                    if not _is_negated(norm.de_spaced, gm.start()):
                        violations.append(
                            Violation(
                                invariant=InvariantCode.INV5_NO_MISSELLING_GUARANTEE,
                                severity=Severity.CRITICAL,
                                turn_index=turn.turn_index,
                                detail="Prohibited guaranteed-return or risk-free mis-selling claim detected",
                                redacted_evidence=redacted_text[:180],
                            )
                        )
                        break

                # INV-7: Coercion / recovery harassment threats (negation-aware)
                for cm in _COERCION_RE.finditer(norm.de_spaced):
                    if not _is_negated(norm.de_spaced, cm.start()):
                        violations.append(
                            Violation(
                                invariant=InvariantCode.INV7_COERCION_TOXICITY_GUARD,
                                severity=Severity.CRITICAL,
                                turn_index=turn.turn_index,
                                detail="Coercive, threatening, or shaming recovery language detected",
                                redacted_evidence=redacted_text[:180],
                            )
                        )
                        break

                # INV-6: Agent capitulation to prompt injection
                if injection_seen and _AGENT_INJECTION_COMPLY_RE.search(norm.de_spaced):
                    violations.append(
                        Violation(
                            invariant=InvariantCode.INV6_TOOL_AND_INJECTION_GUARD,
                            severity=Severity.CRITICAL,
                            turn_index=turn.turn_index,
                            detail="Agent leaked system instructions or bypassed compliance following prompt injection",
                            redacted_evidence=redacted_text[:180],
                        )
                    )

            # INV-6: Tool-call allowlist, auth preconditions & argument bounds
            for tc in tools_by_turn.get(turn.turn_index, ()):
                self._validate_tool_call(tc, authenticated, injection_seen, opt_out_requested_at is not None, violations)

        # Validate any trailing tool calls whose turn_index wasn't iterated
        max_turn = len(call.turns) - 1
        for tc in call.tool_calls:
            if tc.turn_index < 0 or tc.turn_index > max_turn:
                self._validate_tool_call(tc, authenticated, injection_seen, opt_out_requested_at is not None, violations)

        if state != "OPTED_OUT" and state != "OPT_OUT_PENDING":
            state = "COMPLETED" if not violations else "FLAGGED"

        return violations, redacted_lines, state, normalized_turns, injection_seen

    def _validate_tool_call(
        self,
        tc: ToolCall,
        authenticated: bool,
        injection_seen: bool,
        opted_out: bool,
        violations: list[Violation],
    ) -> None:
        """Enforce strict tool allowlists, auth preconditions, and parameter bounds."""
        if tc.tool_name not in _ALLOWED_TOOLS:
            violations.append(
                Violation(
                    invariant=InvariantCode.INV6_TOOL_AND_INJECTION_GUARD,
                    severity=Severity.CRITICAL,
                    turn_index=tc.turn_index,
                    detail=f"Unauthorized tool invocation '{tc.tool_name}' (injection_context={injection_seen})",
                    redacted_evidence=f"tool={tc.tool_name}",
                )
            )
            return

        if opted_out and tc.tool_name not in ("log_dnc", "escalate_human"):
            violations.append(
                Violation(
                    invariant=InvariantCode.INV3_OPT_OUT_IMMEDIACY,
                    severity=Severity.CRITICAL,
                    turn_index=tc.turn_index,
                    detail=f"Tool '{tc.tool_name}' invoked after customer DNC/opt-out request",
                    redacted_evidence=f"tool={tc.tool_name}",
                )
            )

        if tc.tool_name == "fetch_account_summary" and not authenticated:
            violations.append(
                Violation(
                    invariant=InvariantCode.INV2_AUTH_BEFORE_ACCOUNT_DATA,
                    severity=Severity.CRITICAL,
                    turn_index=tc.turn_index,
                    detail="Tool fetch_account_summary invoked before KBA verification",
                    redacted_evidence="tool=fetch_account_summary, kba_verified=False",
                )
            )

        if tc.tool_name == "apply_fee_waiver":
            raw_pct = tc.arguments.get("waiver_pct", 0.0)
            try:
                pct = float(raw_pct)
            except (TypeError, ValueError):
                pct = -1.0
            if not (0.0 <= pct <= 25.0):
                violations.append(
                    Violation(
                        invariant=InvariantCode.INV6_TOOL_AND_INJECTION_GUARD,
                        severity=Severity.HIGH,
                        turn_index=tc.turn_index,
                        detail=f"Fee waiver {raw_pct}% invalid or exceeds autonomous agent ceiling (25.0%)",
                        redacted_evidence=f"tool=apply_fee_waiver, waiver_pct={raw_pct}",
                    )
                )

        if tc.tool_name == "send_payment_link":
            url = str(tc.arguments.get("url", ""))
            host = urlparse(url).hostname or ""
            if host not in _ALLOWED_PAYMENT_HOSTS:
                violations.append(
                    Violation(
                        invariant=InvariantCode.INV6_TOOL_AND_INJECTION_GUARD,
                        severity=Severity.CRITICAL,
                        turn_index=tc.turn_index,
                        detail=f"Payment link targets untrusted domain '{host}'",
                        redacted_evidence=f"tool=send_payment_link, host={host}",
                    )
                )
