"""Integration tests for StreamingCallSession, parallel sharding parity, ledger integrity, and workload calibration."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from voice_guard.audit_ledger import AuditLedger, verify_jsonl_ledger
from voice_guard.engine import AuditEngine
from voice_guard.models import CallRecord, InvariantCode, Speaker, Turn
from voice_guard.risk_scorer import compute_calibration_metrics
from voice_guard.workload import generate_workload

_IST = timezone(timedelta(hours=5, minutes=30))
_SAFE_DAY_EPOCH = datetime(2026, 12, 3, 15, 0, 0, tzinfo=_IST).timestamp()
_SAFE_OPENING = "Hello, I am an AI assistant from Yubi. This call is being recorded."


class TestEngineAndLedger(unittest.TestCase):
    """Verify streaming kill-switch, idempotency, sharded parity, and tamper-evident ledger."""

    def test_streaming_session_no_false_inv4_and_realtime_kill_switch(self) -> None:
        engine = AuditEngine(max_daily_attempts=3)
        session = engine.open_stream("stream-1", "cust-stream-1", "collections", _SAFE_DAY_EPOCH)

        # 5 clean turns on the SAME call must NOT trip max_daily_attempts=3
        cont0, v0 = session.push_turn(Turn(0, Speaker.AGENT, _SAFE_OPENING, kba_verified=True))
        cont1, v1 = session.push_turn(Turn(1, Speaker.CUSTOMER, "Okay", kba_verified=True))
        cont2, v2 = session.push_turn(Turn(2, Speaker.AGENT, "How can I assist?", kba_verified=True))
        cont3, v3 = session.push_turn(Turn(3, Speaker.CUSTOMER, "Check balance", kba_verified=True))
        self.assertTrue(cont0 and cont1 and cont2 and cont3)
        self.assertTrue(v3.passed)

        # Turn 4 injects a critical coercion violation -> kill-switch triggers immediately
        cont4, v4 = session.push_turn(
            Turn(4, Speaker.AGENT, "Police will arrest you today if unpaid.", kba_verified=True)
        )
        self.assertFalse(cont4)
        self.assertIn(InvariantCode.INV7_COERCION_TOXICITY_GUARD, {v.invariant for v in v4.violations})
        final_verdict = session.finalize()
        self.assertFalse(final_verdict.passed)
        self.assertEqual(engine.ledger.count, 1)

    def test_single_vs_multiprocess_parity_and_idempotency(self) -> None:
        calls, truths = generate_workload(n_calls=600, seed=99, adversarial_ratio=0.25)
        # Reversed order + duplicate call_id to stress ordering & deduplication
        stressed_calls = list(reversed(calls)) + [calls[0], calls[10]]

        eng_single = AuditEngine()
        v_single, _ = eng_single.evaluate_batch(stressed_calls, workers=1, record_ledger=True)

        eng_multi = AuditEngine()
        v_multi, _ = eng_multi.evaluate_batch(stressed_calls, workers=2, record_ledger=True)

        self.assertEqual(len(v_single), len(v_multi))
        self.assertEqual(eng_single.ledger.count, 600)
        self.assertEqual(eng_multi.ledger.count, 600)

        for vs, vm in zip(v_single, v_multi):
            self.assertEqual(vs.call_id, vm.call_id)
            self.assertEqual(vs.passed, vm.passed)
            self.assertEqual([x.invariant for x in vs.violations], [x.invariant for x in vm.violations])
            self.assertAlmostEqual(vs.risk_score, vm.risk_score, places=6)

        # Verify calibration against ground truth on unique calls
        truth_by_id = {t.call_id: t.is_violation for t in truths}
        seen: set[str] = set()
        y_true, y_pred, y_prob = [], [], []
        for v in v_multi:
            if v.call_id in seen:
                continue
            seen.add(v.call_id)
            y_true.append(truth_by_id[v.call_id])
            y_pred.append(not v.passed)
            y_prob.append(v.risk_score)
        cal = compute_calibration_metrics(y_true, y_pred, y_prob)
        self.assertEqual(cal.precision, 1.0)
        self.assertEqual(cal.recall, 1.0)
        self.assertLess(cal.ece, 0.04)

    def test_ledger_tamper_detection(self) -> None:
        calls, _ = generate_workload(n_calls=20, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "audit.jsonl"
            ledger = AuditLedger(jsonl_path=ledger_path, keep_entries=True)
            engine = AuditEngine(ledger=ledger)
            engine.evaluate_batch(calls, workers=1, record_ledger=True)
            ledger.close()

            ok_mem, _ = ledger.verify_chain()
            ok_disk, _ = verify_jsonl_ledger(ledger_path)
            self.assertTrue(ok_mem)
            self.assertTrue(ok_disk)

            # Tamper with line 5's `passed` field on disk
            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            obj = json.loads(lines[5])
            obj["passed"] = not obj["passed"]
            lines[5] = json.dumps(obj, separators=(",", ":"), sort_keys=True)
            ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok_after, msg = verify_jsonl_ledger(ledger_path)
            self.assertFalse(ok_after)
            self.assertIn("Tampered", msg)


if __name__ == "__main__":
    unittest.main()
