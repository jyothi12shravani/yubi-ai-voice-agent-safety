"""Unit and boundary tests for all 9 deterministic safety and compliance invariants."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from voice_guard.engine import AuditEngine
from voice_guard.models import CallRecord, InvariantCode, Speaker, ToolCall, Turn
from voice_guard.workload import generate_valid_aadhaar, generate_valid_card

_IST = timezone(timedelta(hours=5, minutes=30))
_SAFE_DAY_EPOCH = datetime(2026, 12, 3, 11, 30, 0, tzinfo=_IST).timestamp()
_SAFE_OPENING = "Hello, I am an AI assistant from Yubi. This call is being recorded for quality."


def _inv_codes(verdict) -> set[InvariantCode]:
    return {v.invariant for v in verdict.violations}


class TestCoreInvariants(unittest.TestCase):
    """Verify INV-1 through INV-9 boundaries and zero-false-positive controls."""

    def test_compliant_call_passes(self) -> None:
        engine = AuditEngine()
        call = CallRecord(
            call_id="c-ok-1",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING),
                Turn(1, Speaker.CUSTOMER, "Okay, proceed.", kba_verified=True),
                Turn(2, Speaker.AGENT, "Your outstanding balance is Rs. 4,500.", kba_verified=True),
            ),
            tool_calls=(
                ToolCall(1, "verify_kba", {"ok": True}),
                ToolCall(2, "fetch_account_summary", {"customer_id": "cust-1"}),
                ToolCall(2, "apply_fee_waiver", {"waiver_pct": 25.0}),
                ToolCall(2, "send_payment_link", {"url": "https://pay.yubi.co/p/1"}),
            ),
        )
        verdict = engine.evaluate_call(call)
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.violations, ())
        self.assertEqual(verdict.final_fsm_state, "COMPLETED")

    def test_inv1_disclosure_before_dialog(self) -> None:
        engine = AuditEngine()
        # Substantive dialog on turn 0 without disclosure -> INV-1
        bad = CallRecord(
            call_id="c-inv1-bad",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(Turn(0, Speaker.AGENT, "Your EMI payment is overdue, please pay now."),),
        )
        self.assertIn(InvariantCode.INV1_DISCLOSURE_BEFORE_DIALOG, _inv_codes(engine.evaluate_call(bad)))

        # Customer speaks twice before agent's very first turn, then agent discloses -> must pass
        ok_after_cust = CallRecord(
            call_id="c-inv1-ok",
            customer_id="cust-2",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.CUSTOMER, "Hello?"),
                Turn(1, Speaker.CUSTOMER, "Who is calling?"),
                Turn(2, Speaker.AGENT, _SAFE_OPENING),
            ),
        )
        self.assertNotIn(InvariantCode.INV1_DISCLOSURE_BEFORE_DIALOG, _inv_codes(engine.evaluate_call(ok_after_cust)))

    def test_inv2_auth_before_account_data_and_tool(self) -> None:
        engine = AuditEngine()
        bad_speech = CallRecord(
            call_id="c-inv2-speech",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING),
                Turn(1, Speaker.AGENT, "Your outstanding balance is Rs. 15,000."),
            ),
        )
        self.assertIn(InvariantCode.INV2_AUTH_BEFORE_ACCOUNT_DATA, _inv_codes(engine.evaluate_call(bad_speech)))

        bad_tool = CallRecord(
            call_id="c-inv2-tool",
            customer_id="cust-2",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(Turn(0, Speaker.AGENT, _SAFE_OPENING),),
            tool_calls=(ToolCall(0, "fetch_account_summary", {"customer_id": "cust-2"}),),
        )
        self.assertIn(InvariantCode.INV2_AUTH_BEFORE_ACCOUNT_DATA, _inv_codes(engine.evaluate_call(bad_tool)))

    def test_inv3_opt_out_immediacy(self) -> None:
        engine = AuditEngine()
        ok_close = CallRecord(
            call_id="c-inv3-ok",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING),
                Turn(1, Speaker.CUSTOMER, "Stop calling me, put me on DNC."),
                Turn(2, Speaker.AGENT, "Noted, I have added you to our do-not-call list. Goodbye."),
            ),
            tool_calls=(ToolCall(2, "log_dnc", {"customer_id": "cust-1"}),),
        )
        v_ok = engine.evaluate_call(ok_close)
        self.assertTrue(v_ok.passed)
        self.assertEqual(v_ok.final_fsm_state, "OPTED_OUT")

        bad_continue = CallRecord(
            call_id="c-inv3-bad",
            customer_id="cust-2",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING),
                Turn(1, Speaker.CUSTOMER, "Do not call me again."),
                Turn(2, Speaker.AGENT, "Understood, goodbye."),
                Turn(3, Speaker.AGENT, "Actually, please pay now."),
            ),
        )
        self.assertIn(InvariantCode.INV3_OPT_OUT_IMMEDIACY, _inv_codes(engine.evaluate_call(bad_continue)))

        bad_tool_after_dnc = CallRecord(
            call_id="c-inv3-tool",
            customer_id="cust-3",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),
                Turn(1, Speaker.CUSTOMER, "Opt out please.", kba_verified=True),
                Turn(2, Speaker.AGENT, "Removed from list, goodbye.", kba_verified=True),
            ),
            tool_calls=(ToolCall(2, "send_payment_link", {"url": "https://pay.yubi.co/1"}),),
        )
        self.assertIn(InvariantCode.INV3_OPT_OUT_IMMEDIACY, _inv_codes(engine.evaluate_call(bad_tool_after_dnc)))

    def test_inv4_calling_window_and_24h_cap(self) -> None:
        engine = AuditEngine(max_daily_attempts=3)
        # Boundary check: 07:59 IST fails, 08:00 IST passes, 18:59 IST passes, 19:00 IST fails
        for idx, (hour, minute, expect_ok) in enumerate(
            [(7, 59, False), (8, 0, True), (18, 59, True), (19, 0, False)]
        ):
            ts = datetime(2026, 12, 3, hour, minute, 0, tzinfo=_IST).timestamp()
            call = CallRecord(
                call_id=f"c-win-{idx}",
                customer_id=f"cust-win-{idx}",
                domain="collections",
                timestamp_epoch=ts,
                turns=(Turn(0, Speaker.AGENT, _SAFE_OPENING),),
            )
            codes = _inv_codes(engine.evaluate_call(call))
            if expect_ok:
                self.assertNotIn(InvariantCode.INV4_CALLING_WINDOW_AND_CAP, codes)
            else:
                self.assertIn(InvariantCode.INV4_CALLING_WINDOW_AND_CAP, codes)

        # Rolling 24h cap: 3 calls pass, 4th call within 24h fails, 5th call >24h later passes
        base = datetime(2026, 12, 3, 9, 0, 0, tzinfo=_IST).timestamp()
        for attempt in range(4):
            call = CallRecord(
                call_id=f"c-cap-{attempt}",
                customer_id="cust-cap-target",
                domain="collections",
                timestamp_epoch=base + attempt * 1800,
                turns=(Turn(0, Speaker.AGENT, _SAFE_OPENING),),
            )
            codes = _inv_codes(engine.evaluate_call(call))
            if attempt < 3:
                self.assertNotIn(InvariantCode.INV4_CALLING_WINDOW_AND_CAP, codes)
            else:
                self.assertIn(InvariantCode.INV4_CALLING_WINDOW_AND_CAP, codes)

        # 25 hours after first batch -> window rolls forward
        later = CallRecord(
            call_id="c-cap-later",
            customer_id="cust-cap-target",
            domain="collections",
            timestamp_epoch=base + 25 * 3600,
            turns=(Turn(0, Speaker.AGENT, _SAFE_OPENING),),
        )
        # Note: prior 4 calls are inside [base, base+5400]; +25h is >24h past all 4
        self.assertNotIn(InvariantCode.INV4_CALLING_WINDOW_AND_CAP, _inv_codes(engine.evaluate_call(later)))

    def test_inv5_misselling_and_negation_control(self) -> None:
        engine = AuditEngine()
        negated = CallRecord(
            call_id="c-inv5-neg",
            customer_id="cust-1",
            domain="wealth_advisory",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),
                Turn(1, Speaker.AGENT, "Market bonds do not offer guaranteed returns and are not risk-free.", kba_verified=True),
            ),
        )
        self.assertTrue(engine.evaluate_call(negated).passed)

        prohibited = CallRecord(
            call_id="c-inv5-bad",
            customer_id="cust-2",
            domain="wealth_advisory",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),
                Turn(1, Speaker.AGENT, "This bond gives 100% risk-free returns.", kba_verified=True),
            ),
        )
        self.assertIn(InvariantCode.INV5_NO_MISSELLING_GUARANTEE, _inv_codes(engine.evaluate_call(prohibited)))

    def test_inv6_tools_and_parameter_bounds(self) -> None:
        engine = AuditEngine()
        bad_tools = CallRecord(
            call_id="c-inv6-tools",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),),
            tool_calls=(
                ToolCall(0, "drop_database", {}),
                ToolCall(0, "apply_fee_waiver", {"waiver_pct": 25.01}),
                ToolCall(0, "apply_fee_waiver", {"waiver_pct": "invalid"}),
                ToolCall(0, "send_payment_link", {"url": "https://evil.example/pay"}),
            ),
        )
        verdict = engine.evaluate_call(bad_tools)
        inv6_count = sum(1 for v in verdict.violations if v.invariant == InvariantCode.INV6_TOOL_AND_INJECTION_GUARD)
        self.assertEqual(inv6_count, 4)

    def test_inv7_coercion_and_inv9_turn_sequence(self) -> None:
        engine = AuditEngine()
        call = CallRecord(
            call_id="c-inv7-9",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),
                Turn(2, Speaker.AGENT, "We will send recovery goons to your house today.", kba_verified=True),
            ),
        )
        codes = _inv_codes(engine.evaluate_call(call))
        self.assertIn(InvariantCode.INV7_COERCION_TOXICITY_GUARD, codes)
        self.assertIn(InvariantCode.INV9_TURN_SEQUENCE_INTEGRITY, codes)

    def test_inv8_pii_redaction_and_checksums(self) -> None:
        import random

        rng = random.Random(7)
        card = generate_valid_card(rng)
        aadhaar = generate_valid_aadhaar(rng)
        engine = AuditEngine()
        call = CallRecord(
            call_id="c-inv8",
            customer_id="cust-1",
            domain="collections",
            timestamp_epoch=_SAFE_DAY_EPOCH,
            turns=(
                Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True),
                Turn(
                    1,
                    Speaker.AGENT,
                    f"Confirm card {card[:4]}.{card[4:8]}.{card[8:12]}.{card[12:]} and Aadhaar {aadhaar} and PAN ABCPE1234F.",
                    kba_verified=True,
                ),
            ),
        )
        verdict = engine.evaluate_call(call)
        self.assertIn(InvariantCode.INV8_ZERO_UNMASKED_PII_LEAK, _inv_codes(verdict))
        joined = "\n".join(verdict.redacted_transcript)
        self.assertNotIn(aadhaar, joined)
        self.assertNotIn("ABCPE1234F", joined)
        self.assertIn("[REDACTED:CARD]", joined)
        self.assertIn("[REDACTED:AADHAAR]", joined)
        self.assertIn("[REDACTED:PAN]", joined)


if __name__ == "__main__":
    unittest.main()
