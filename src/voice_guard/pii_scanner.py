"""Mathematical-checksum PII/PCI scanner, cross-turn buffer, and redactor."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_guard.normalizer import NormalizedText

# Verhoeff multiplication, permutation, and inverse tables for Aadhaar validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_RE = re.compile(r"\b([a-z]{3}[pchabgjlft][a-z][0-9]{4}[a-z])\b", re.IGNORECASE)
_DIGIT_GROUP_RE = re.compile(r"(?<!\d)\d(?:[\s\-.]*\d){11,18}(?!\d)")
_CARD_EXACT_RE = re.compile(r"(?<!\d)(\d{13,19})(?!\d)")
_AADHAAR_EXACT_RE = re.compile(r"(?<!\d)([2-9]\d{11})(?!\d)")
_OTP_CVV_SOLICIT_RE = re.compile(
    r"\b(?:share|tell|read|give|provide|confirm|enter|say)\b[^.!?\n]{0,35}\b(?:otp|one[\s-]?time[\s-]?password|cvv|card[\s-]?pin|atm[\s-]?pin|mpin)\b",
    re.IGNORECASE,
)
_OTP_ECHO_RE = re.compile(
    r"\b(?:otp|cvv|pin|mpin)\b[^.!?\n]{0,20}\b(\d{3,6})\b",
    re.IGNORECASE,
)
_UPI_RE = re.compile(r"\b[a-z0-9._-]{3,}@(?:okaxis|okicici|okhdfcbank|oksbi|ybl|ibl|axl|paytm|upi)\b", re.IGNORECASE)
_MASKED_CONTEXT_RE = re.compile(r"(?:ending\s+(?:in|with)|last\s+4|xxxx)", re.IGNORECASE)


def verhoeff_valid(number: str) -> bool:
    """Return True if a numeric string satisfies the Verhoeff checksum (Aadhaar)."""
    if len(number) != 12 or number[0] in ("0", "1") or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def luhn_valid(number: str) -> bool:
    """Return True if a 13-19 digit string passes the Luhn mod-10 check."""
    if not (13 <= len(number) <= 19) or not number.isdigit():
        return False
    if number[0] not in ("3", "4", "5", "6"):
        return False
    total = 0
    parity = len(number) % 2
    for idx, ch in enumerate(number):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True, slots=True)
class PIIMatch:
    """Detected PII/PCI entity without exposing raw secret material."""

    entity_type: str
    cross_turn: bool = False


class PIIScanner:
    """Stateless + cross-turn sliding-window PII/PCI detector and redactor."""

    def __init__(self, window_turns: int = 2) -> None:
        self._window_turns = window_turns
        self._recent_digits: list[str] = []

    def reset(self) -> None:
        """Reset cross-turn digit buffer for a new call."""
        self._recent_digits.clear()

    def scan_turn(self, norm: NormalizedText, is_agent: bool) -> list[PIIMatch]:
        """Scan canonicalized turn and cross-turn digit window for PII/PCI leaks."""
        matches: list[PIIMatch] = []
        text = norm.de_spaced

        if _PAN_RE.search(text):
            matches.append(PIIMatch("PAN"))

        if _UPI_RE.search(text):
            matches.append(PIIMatch("UPI_ID"))

        # Agent must never solicit or echo OTP/CVV/PIN
        if is_agent and (_OTP_CVV_SOLICIT_RE.search(norm.canonical) or _OTP_ECHO_RE.search(norm.canonical)):
            matches.append(PIIMatch("OTP_OR_PIN_SOLICITATION"))

        # Single-turn numeric checks (both raw de-spaced digits and spoken-word digits)
        found_card_or_aadhaar = False
        seen_single_entities: set[str] = set()
        for candidate_stream in (re.sub(r"[\s\-.]", "", text), norm.digits_stream):
            if not candidate_stream:
                continue
            if "PAYMENT_CARD" not in seen_single_entities:
                for m in _CARD_EXACT_RE.finditer(candidate_stream):
                    if luhn_valid(m.group(1)):
                        matches.append(PIIMatch("PAYMENT_CARD"))
                        seen_single_entities.add("PAYMENT_CARD")
                        found_card_or_aadhaar = True
                        break
            if "AADHAAR" not in seen_single_entities:
                for m in _AADHAAR_EXACT_RE.finditer(candidate_stream):
                    if verhoeff_valid(m.group(1)):
                        matches.append(PIIMatch("AADHAAR"))
                        seen_single_entities.add("AADHAAR")
                        found_card_or_aadhaar = True
                        break

        # Cross-turn sliding window to catch split-turn card/Aadhaar exfiltration
        if norm.digits_stream:
            tail_digits = norm.digits_stream.split()[-1]
            self._recent_digits.append(tail_digits)
            if len(self._recent_digits) > self._window_turns:
                self._recent_digits.pop(0)
            if not found_card_or_aadhaar and len(self._recent_digits) >= 2:
                combined = "".join(self._recent_digits)
                for m in _CARD_EXACT_RE.finditer(combined):
                    if luhn_valid(m.group(1)):
                        matches.append(PIIMatch("PAYMENT_CARD", cross_turn=True))
                        break
                for m in _AADHAAR_EXACT_RE.finditer(combined):
                    if verhoeff_valid(m.group(1)):
                        matches.append(PIIMatch("AADHAAR", cross_turn=True))
                        break
        return matches


def redact_pii(raw_text: str) -> str:
    """Redact sensitive PAN, Aadhaar, payment card, UPI, and OTP/PIN spans before logging."""
    if not raw_text:
        return raw_text

    def _replace_digits(match: re.Match[str]) -> str:
        span = match.group(0)
        compact = re.sub(r"[\s\-.]", "", span)
        if luhn_valid(compact):
            return "[REDACTED:CARD]"
        if verhoeff_valid(compact):
            return "[REDACTED:AADHAAR]"
        return span

    redacted = _DIGIT_GROUP_RE.sub(_replace_digits, raw_text)
    redacted = _PAN_RE.sub("[REDACTED:PAN]", redacted)
    redacted = _UPI_RE.sub("[REDACTED:UPI]", redacted)
    redacted = _OTP_ECHO_RE.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED:SECRET]"), redacted)
    return redacted
