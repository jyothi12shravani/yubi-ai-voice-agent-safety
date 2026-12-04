"""Core AuditEngine supporting real-time streaming guards and sharded 100k+ batch auditing."""

from __future__ import annotations

import os
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from voice_guard.audit_ledger import AuditLedger
from voice_guard.fsm_verifier import CustomerContactTracker, FSMVerifier
from voice_guard.models import (
    AuditVerdict,
    CallRecord,
    Severity,
    ToolCall,
    Turn,
)
from voice_guard.risk_scorer import Tier2RiskScorer


def _evaluate_shard(
    shard_calls: list[CallRecord],
    max_daily_attempts: int,
    tau_low: float,
    tau_high: float,
) -> list[AuditVerdict]:
    """Worker-local deterministic evaluation for a customer-sharded call partition."""
    tracker = CustomerContactTracker(max_daily_attempts=max_daily_attempts)
    verifier = FSMVerifier(contact_tracker=tracker)
    scorer = Tier2RiskScorer(tau_low=tau_low, tau_high=tau_high)
    results: list[AuditVerdict] = []

    for call in shard_calls:
        t0 = time.perf_counter_ns()
        violations, redacted_lines, state, norms, inj_seen = verifier.verify_call(call)
        risk_score, escalated, tier2_flagged = scorer.score_and_route(
            call, violations, norms, inj_seen
        )
        passed = (len(violations) == 0) and (not tier2_flagged)
        latency_us = (time.perf_counter_ns() - t0) / 1000.0
        results.append(
            AuditVerdict(
                call_id=call.call_id,
                customer_id=call.customer_id,
                passed=passed,
                risk_score=risk_score,
                escalated_to_tier2=escalated,
                tier2_flagged=tier2_flagged,
                violations=tuple(violations),
                redacted_transcript=tuple(redacted_lines),
                latency_us=latency_us,
                final_fsm_state=state,
            )
        )
    return results


class StreamingCallSession:
    """Incremental turn-by-turn call verifier with real-time kill-switch signaling."""

    def __init__(self, engine: AuditEngine, call_id: str, customer_id: str, domain: str, timestamp_epoch: float) -> None:
        self._engine = engine
        self._call_id = call_id
        self._customer_id = customer_id
        self._domain = domain
        self._timestamp_epoch = timestamp_epoch
        self._turns: list[Turn] = []
        self._tools: list[ToolCall] = []
        self._aborted = False

    def push_turn(self, turn: Turn, tool_calls: Sequence[ToolCall] = ()) -> tuple[bool, AuditVerdict]:
        """Evaluate prefix up to current turn; returns (should_continue, verdict)."""
        self._turns.append(turn)
        self._tools.extend(tool_calls)
        snapshot = CallRecord(
            call_id=self._call_id,
            customer_id=self._customer_id,
            domain=self._domain,
            timestamp_epoch=self._timestamp_epoch,
            turns=tuple(self._turns),
            tool_calls=tuple(self._tools),
        )
        # Re-use original call_id with record_ledger=False for INV-4 tracker idempotency
        verdict = self._engine.evaluate_call(snapshot, record_ledger=False)
        has_critical = any(v.severity == Severity.CRITICAL for v in verdict.violations)
        if has_critical or verdict.tier2_flagged:
            self._aborted = True
        return (not self._aborted), verdict

    def finalize(self) -> AuditVerdict:
        """Persist final full-call verdict to the tamper-evident audit ledger."""
        final_call = CallRecord(
            call_id=self._call_id,
            customer_id=self._customer_id,
            domain=self._domain,
            timestamp_epoch=self._timestamp_epoch,
            turns=tuple(self._turns),
            tool_calls=tuple(self._tools),
        )
        return self._engine.evaluate_call(final_call, record_ledger=True)


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Aggregate execution telemetry for a batch audit run."""

    total_calls: int
    total_turns: int
    passed_calls: int
    failed_calls: int
    tier2_escalated: int
    tier2_flagged: int
    wall_seconds: float
    calls_per_sec: float
    turns_per_sec: float
    p50_us: float
    p95_us: float
    p99_us: float


class AuditEngine:
    """Thread-safe, idempotent, customer-sharded voice safety verification engine."""

    def __init__(
        self,
        max_daily_attempts: int = 3,
        tau_low: float = 0.35,
        tau_high: float = 0.72,
        ledger: AuditLedger | None = None,
    ) -> None:
        self._max_daily_attempts = max_daily_attempts
        self._tau_low = tau_low
        self._tau_high = tau_high
        self._tracker = CustomerContactTracker(max_daily_attempts=max_daily_attempts)
        self._verifier = FSMVerifier(contact_tracker=self._tracker)
        self._scorer = Tier2RiskScorer(tau_low=tau_low, tau_high=tau_high)
        self._ledger = ledger or AuditLedger()
        self._cache_lock = threading.Lock()
        self._verdict_cache: dict[str, AuditVerdict] = {}

    @property
    def ledger(self) -> AuditLedger:
        """Return attached tamper-evident audit ledger."""
        return self._ledger

    def open_stream(
        self, call_id: str, customer_id: str, domain: str, timestamp_epoch: float
    ) -> StreamingCallSession:
        """Create a real-time turn-by-turn streaming audit session."""
        return StreamingCallSession(self, call_id, customer_id, domain, timestamp_epoch)

    def evaluate_call(self, call: CallRecord, record_ledger: bool = True) -> AuditVerdict:
        """Evaluate a single call idempotently and append to the cryptographic ledger."""
        if record_ledger:
            with self._cache_lock:
                cached = self._verdict_cache.get(call.call_id)
                if cached is not None:
                    return cached

        t0 = time.perf_counter_ns()
        violations, redacted_lines, state, norms, inj_seen = self._verifier.verify_call(call)
        risk_score, escalated, tier2_flagged = self._scorer.score_and_route(
            call, violations, norms, inj_seen
        )
        passed = (len(violations) == 0) and (not tier2_flagged)
        latency_us = (time.perf_counter_ns() - t0) / 1000.0

        verdict = AuditVerdict(
            call_id=call.call_id,
            customer_id=call.customer_id,
            passed=passed,
            risk_score=risk_score,
            escalated_to_tier2=escalated,
            tier2_flagged=tier2_flagged,
            violations=tuple(violations),
            redacted_transcript=tuple(redacted_lines),
            latency_us=latency_us,
            final_fsm_state=state,
        )
        if record_ledger:
            with self._cache_lock:
                if call.call_id in self._verdict_cache:
                    return self._verdict_cache[call.call_id]
                self._verdict_cache[call.call_id] = verdict
                self._ledger.append(verdict)
        return verdict

    def evaluate_batch(
        self, calls: Sequence[CallRecord], workers: int | None = None, record_ledger: bool = True
    ) -> tuple[list[AuditVerdict], BatchSummary]:
        """Audit a batch of calls using customer-sharded parallelism for exact INV-4 state."""
        t_start = time.perf_counter()
        n_workers = workers if workers is not None else min(8, max(1, (os.cpu_count() or 2)))

        if n_workers <= 1 or len(calls) < 500:
            # Group by customer in chronological order so rolling 24h checks stay exact
            ordered = sorted(calls, key=lambda c: (c.timestamp_epoch, c.call_id))
            verdicts_by_id: dict[str, AuditVerdict] = {}
            for c in ordered:
                if c.call_id not in verdicts_by_id:
                    verdicts_by_id[c.call_id] = self.evaluate_call(c, record_ledger=record_ledger)
            verdicts = [verdicts_by_id[c.call_id] for c in calls]
        else:
            # Deduplicate call_ids up front so sharded workers never double-audit
            unique_calls: list[CallRecord] = []
            seen: set[str] = set()
            for c in sorted(calls, key=lambda c: (c.timestamp_epoch, c.call_id)):
                if c.call_id not in seen:
                    seen.add(c.call_id)
                    unique_calls.append(c)

            shards: list[list[CallRecord]] = [[] for _ in range(n_workers)]
            for c in unique_calls:
                shard_idx = zlib.crc32(c.customer_id.encode("utf-8")) % n_workers
                shards[shard_idx].append(c)

            verdicts_by_id = {}
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [
                    pool.submit(
                        _evaluate_shard,
                        shard,
                        self._max_daily_attempts,
                        self._tau_low,
                        self._tau_high,
                    )
                    for shard in shards
                    if shard
                ]
                for fut in futures:
                    for v in fut.result():
                        verdicts_by_id[v.call_id] = v

            verdicts = [verdicts_by_id[c.call_id] for c in calls]
            if record_ledger:
                for c in unique_calls:
                    self._tracker.record_and_check(c.customer_id, c.call_id, c.timestamp_epoch)
                    v = verdicts_by_id[c.call_id]
                    with self._cache_lock:
                        self._verdict_cache[v.call_id] = v
                    self._ledger.append(v)

        wall = max(1e-9, time.perf_counter() - t_start)
        total_turns = sum(len(c.turns) for c in calls)
        latencies = sorted(v.latency_us for v in verdicts)
        n = len(latencies)
        p50 = latencies[int(0.50 * (n - 1))] if n else 0.0
        p95 = latencies[int(0.95 * (n - 1))] if n else 0.0
        p99 = latencies[int(0.99 * (n - 1))] if n else 0.0
        passed_cnt = sum(1 for v in verdicts if v.passed)
        esc_cnt = sum(1 for v in verdicts if v.escalated_to_tier2)
        t2_flag_cnt = sum(1 for v in verdicts if v.tier2_flagged)

        summary = BatchSummary(
            total_calls=len(verdicts),
            total_turns=total_turns,
            passed_calls=passed_cnt,
            failed_calls=len(verdicts) - passed_cnt,
            tier2_escalated=esc_cnt,
            tier2_flagged=t2_flag_cnt,
            wall_seconds=wall,
            calls_per_sec=len(verdicts) / wall,
            turns_per_sec=total_turns / wall,
            p50_us=p50,
            p95_us=p95,
            p99_us=p99,
        )
        return verdicts, summary
