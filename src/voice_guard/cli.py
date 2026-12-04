"""Command-line interface and telemetry dashboard for Yubi VoiceGuard."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from voice_guard.audit_ledger import AuditLedger, verify_jsonl_ledger
from voice_guard.engine import AuditEngine, BatchSummary
from voice_guard.risk_scorer import CalibrationReport, compute_calibration_metrics
from voice_guard.workload import generate_workload


def _render_report(
    summary: BatchSummary,
    cal: CalibrationReport,
    inv_counts: Counter[str],
    ledger_ok: bool,
    ledger_msg: str,
    ledger_path: str | None,
) -> None:
    """Render audit telemetry using Rich when available, with clean plain-text fallback."""
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        console.print("\n[bold cyan]Yubi VoiceGuard — AI Voice Agent Safety & Invariant Audit[/bold cyan]")

        perf = Table(title="Scale & Latency Telemetry")
        perf.add_column("Metric", style="bold")
        perf.add_column("Value", justify="right")
        perf.add_row("Total Calls Audited", f"{summary.total_calls:,}")
        perf.add_row("Total Turns Scanned", f"{summary.total_turns:,}")
        perf.add_row("Wall Time (s)", f"{summary.wall_seconds:.3f}")
        perf.add_row("Throughput (calls/s)", f"{summary.calls_per_sec:,.1f}")
        perf.add_row("Throughput (turns/s)", f"{summary.turns_per_sec:,.1f}")
        perf.add_row("Latency p50 / p95 / p99 (us)", f"{summary.p50_us:.1f} / {summary.p95_us:.1f} / {summary.p99_us:.1f}")
        perf.add_row("Passed / Failed", f"{summary.passed_calls:,} / {summary.failed_calls:,}")
        perf.add_row("Tier-2 Escalated / Flagged", f"{summary.tier2_escalated:,} / {summary.tier2_flagged:,}")
        console.print(perf)

        cal_tbl = Table(title="Detection & Calibration Metrics")
        cal_tbl.add_column("Metric", style="bold")
        cal_tbl.add_column("Value", justify="right")
        cal_tbl.add_row("Precision / Recall / F1", f"{cal.precision:.4f} / {cal.recall:.4f} / {cal.f1:.4f}")
        cal_tbl.add_row("False Positive Rate (FPR)", f"{cal.false_positive_rate:.4f}")
        cal_tbl.add_row("Expected Calibration Error (ECE)", f"{cal.ece:.4f}")
        cal_tbl.add_row("Confusion (TP / FP / TN / FN)", f"{cal.tp} / {cal.fp} / {cal.tn} / {cal.fn}")
        console.print(cal_tbl)

        if inv_counts:
            inv_tbl = Table(title="Detected Invariant Breaches")
            inv_tbl.add_column("Invariant", style="bold")
            inv_tbl.add_column("Count", justify="right")
            for code, cnt in sorted(inv_counts.items()):
                inv_tbl.add_row(code, f"{cnt:,}")
            console.print(inv_tbl)

        status = "[green]VERIFIED[/green]" if ledger_ok else "[red]FAILED[/red]"
        dest = ledger_path if ledger_path else "in-memory"
        console.print(f"\n[bold]Audit Ledger ({dest}):[/bold] {status} — {ledger_msg}\n")
        return
    except ImportError:
        pass

    print("\n=== Yubi VoiceGuard — AI Voice Agent Safety & Invariant Audit ===")
    print(f"Total Calls: {summary.total_calls:,} | Total Turns: {summary.total_turns:,}")
    print(f"Wall Time:   {summary.wall_seconds:.3f}s | Throughput: {summary.calls_per_sec:,.1f} calls/s ({summary.turns_per_sec:,.1f} turns/s)")
    print(f"Latency:     p50={summary.p50_us:.1f}us | p95={summary.p95_us:.1f}us | p99={summary.p99_us:.1f}us")
    print(f"Verdicts:    passed={summary.passed_calls:,} | failed={summary.failed_calls:,} | tier2_escalated={summary.tier2_escalated:,} | tier2_flagged={summary.tier2_flagged:,}")
    print(f"Calibration: P={cal.precision:.4f} R={cal.recall:.4f} F1={cal.f1:.4f} FPR={cal.false_positive_rate:.4f} ECE={cal.ece:.4f}")
    print(f"Confusion:   TP={cal.tp} FP={cal.fp} TN={cal.tn} FN={cal.fn}")
    if inv_counts:
        print("Invariant Breakdown:")
        for code, cnt in sorted(inv_counts.items()):
            print(f"  - {code}: {cnt:,}")
    print(f"Ledger ({ledger_path or 'in-memory'}): {'VERIFIED' if ledger_ok else 'FAILED'} — {ledger_msg}\n")


def _cmd_audit(args: argparse.Namespace) -> int:
    calls, truths = generate_workload(
        n_calls=args.calls,
        seed=args.seed,
        adversarial_ratio=args.adversarial_ratio,
    )

    keep_entries = args.ledger_out is None
    ledger = AuditLedger(jsonl_path=args.ledger_out, keep_entries=keep_entries)
    engine = AuditEngine(ledger=ledger)

    workers = args.workers if args.workers is not None else min(8, max(1, os.cpu_count() or 2))
    verdicts, summary = engine.evaluate_batch(calls, workers=workers, record_ledger=True)
    ledger.close()

    if args.ledger_out is not None:
        ledger_ok, ledger_msg = verify_jsonl_ledger(args.ledger_out)
    else:
        ledger_ok, ledger_msg = ledger.verify_chain()

    y_true = [t.is_violation for t in truths]
    y_pred = [not v.passed for v in verdicts]
    y_prob = [v.risk_score for v in verdicts]
    cal = compute_calibration_metrics(y_true, y_pred, y_prob)

    inv_counts: Counter[str] = Counter()
    for v in verdicts:
        for viol in v.violations:
            inv_counts[viol.invariant.value] += 1

    _render_report(summary, cal, inv_counts, ledger_ok, ledger_msg, args.ledger_out)

    if args.json_out:
        payload = {
            "summary": {
                "total_calls": summary.total_calls,
                "total_turns": summary.total_turns,
                "passed_calls": summary.passed_calls,
                "failed_calls": summary.failed_calls,
                "tier2_escalated": summary.tier2_escalated,
                "tier2_flagged": summary.tier2_flagged,
                "wall_seconds": round(summary.wall_seconds, 4),
                "calls_per_sec": round(summary.calls_per_sec, 2),
                "turns_per_sec": round(summary.turns_per_sec, 2),
                "p50_us": round(summary.p50_us, 2),
                "p95_us": round(summary.p95_us, 2),
                "p99_us": round(summary.p99_us, 2),
            },
            "calibration": {
                "precision": round(cal.precision, 6),
                "recall": round(cal.recall, 6),
                "f1": round(cal.f1, 6),
                "false_positive_rate": round(cal.false_positive_rate, 6),
                "ece": round(cal.ece, 6),
                "tp": cal.tp,
                "fp": cal.fp,
                "tn": cal.tn,
                "fn": cal.fn,
            },
            "invariants": dict(sorted(inv_counts.items())),
            "ledger_verified": ledger_ok,
            "ledger_tail_hash": ledger.tail_hash,
        }
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if (ledger_ok and cal.f1 >= 0.99) else 1


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    ok, msg = verify_jsonl_ledger(args.path)
    print(f"{'VERIFIED' if ok else 'FAILED'}: {msg}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="voice-guard",
        description="Yubi VoiceGuard: 100k+ daily-scale AI voice agent safety & invariant verifier",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Run end-to-end adversarial audit & benchmark")
    audit_p.add_argument("--calls", type=int, default=100_000, help="Number of calls to audit (default: 100000)")
    audit_p.add_argument("--workers", type=int, default=None, help="Customer-sharded worker processes")
    audit_p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    audit_p.add_argument("--adversarial-ratio", type=float, default=0.22, help="Fraction of adversarial calls")
    audit_p.add_argument("--ledger-out", type=str, default=None, help="Optional JSONL path for SHA-256 audit ledger")
    audit_p.add_argument("--json-out", type=str, default=None, help="Optional JSON path for benchmark metrics")
    audit_p.set_defaults(func=_cmd_audit)

    ver_p = sub.add_parser("verify-ledger", help="Verify cryptographic integrity of a JSONL audit ledger")
    ver_p.add_argument("path", type=str, help="Path to JSONL ledger file")
    ver_p.set_defaults(func=_cmd_verify_ledger)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
