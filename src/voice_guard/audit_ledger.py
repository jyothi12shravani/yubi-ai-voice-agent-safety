"""Tamper-evident SHA-256 hash-chained audit ledger with idempotent ingestion."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from voice_guard.models import AuditVerdict

_GENESIS_HASH = "0" * 64


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """Single immutable audit record linked to its predecessor by SHA-256."""

    seq: int
    call_id: str
    passed: bool
    risk_score: float
    violation_codes: tuple[str, ...]
    redacted_transcript_digest: str
    prev_hash: str
    entry_hash: str

    def to_json(self) -> str:
        """Serialize ledger entry to canonical JSON line."""
        return json.dumps(
            {
                "seq": self.seq,
                "call_id": self.call_id,
                "passed": self.passed,
                "risk_score": round(self.risk_score, 6),
                "violation_codes": list(self.violation_codes),
                "redacted_transcript_digest": self.redacted_transcript_digest,
                "prev_hash": self.prev_hash,
                "entry_hash": self.entry_hash,
            },
            separators=(",", ":"),
            sort_keys=True,
        )


def _compute_entry_hash(
    seq: int,
    call_id: str,
    passed: bool,
    risk_score: float,
    violation_codes: tuple[str, ...],
    transcript_digest: str,
    prev_hash: str,
) -> str:
    payload = f"{seq}|{call_id}|{int(passed)}|{risk_score:.6f}|{','.join(violation_codes)}|{transcript_digest}|{prev_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditLedger:
    """Thread-safe, idempotent, hash-chained audit ledger."""

    def __init__(self, jsonl_path: str | Path | None = None, keep_entries: bool = True) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._tail_hash = _GENESIS_HASH
        self._recorded_calls: set[str] = set()
        self._keep_entries = keep_entries
        self._entries: list[LedgerEntry] = []
        self._file: TextIO | None = None
        if jsonl_path is not None:
            p = Path(jsonl_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._file = p.open("w", encoding="utf-8")

    def append(self, verdict: AuditVerdict) -> LedgerEntry | None:
        """Append verdict idempotently; returns None if call_id was already recorded."""
        codes = tuple(v.invariant.value for v in verdict.violations)
        transcript_blob = "\n".join(verdict.redacted_transcript)
        transcript_digest = hashlib.sha256(transcript_blob.encode("utf-8")).hexdigest()

        with self._lock:
            if verdict.call_id in self._recorded_calls:
                return None

            entry_hash = _compute_entry_hash(
                seq=self._seq,
                call_id=verdict.call_id,
                passed=verdict.passed,
                risk_score=verdict.risk_score,
                violation_codes=codes,
                transcript_digest=transcript_digest,
                prev_hash=self._tail_hash,
            )
            entry = LedgerEntry(
                seq=self._seq,
                call_id=verdict.call_id,
                passed=verdict.passed,
                risk_score=verdict.risk_score,
                violation_codes=codes,
                redacted_transcript_digest=transcript_digest,
                prev_hash=self._tail_hash,
                entry_hash=entry_hash,
            )
            self._recorded_calls.add(verdict.call_id)
            self._tail_hash = entry_hash
            self._seq += 1
            if self._keep_entries:
                self._entries.append(entry)
            if self._file is not None:
                self._file.write(entry.to_json() + "\n")
            return entry

    @property
    def count(self) -> int:
        """Total unique calls persisted in the ledger."""
        return self._seq

    @property
    def tail_hash(self) -> str:
        """Latest cryptographic head hash of the chain."""
        return self._tail_hash

    @property
    def entries(self) -> list[LedgerEntry]:
        """Return recorded entries (when keep_entries=True)."""
        return list(self._entries)

    def verify_chain(self) -> tuple[bool, str]:
        """Verify continuity and SHA-256 integrity across all stored entries."""
        prev = _GENESIS_HASH
        for idx, e in enumerate(self._entries):
            if e.seq != idx:
                return False, f"Sequence mismatch at index {idx}: got {e.seq}"
            if e.prev_hash != prev:
                return False, f"Broken prev_hash link at seq {idx}"
            expected = _compute_entry_hash(
                seq=e.seq,
                call_id=e.call_id,
                passed=e.passed,
                risk_score=e.risk_score,
                violation_codes=e.violation_codes,
                transcript_digest=e.redacted_transcript_digest,
                prev_hash=e.prev_hash,
            )
            if e.entry_hash != expected:
                return False, f"Tampered entry_hash at seq {idx}"
            prev = e.entry_hash
        return True, f"Verified {len(self._entries)} chained entries (head={prev[:12]}...)"

    def close(self) -> None:
        """Flush and close optional JSONL file sink."""
        with self._lock:
            if self._file is not None:
                self._file.flush()
                self._file.close()
                self._file = None


def verify_jsonl_ledger(path: str | Path) -> tuple[bool, str]:
    """Verify an exported JSONL audit ledger file from disk."""
    p = Path(path)
    prev = _GENESIS_HASH
    count = 0
    with p.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj["seq"] != idx:
                return False, f"Sequence mismatch at line {idx}"
            if obj["prev_hash"] != prev:
                return False, f"Broken prev_hash at line {idx}"
            expected = _compute_entry_hash(
                seq=obj["seq"],
                call_id=obj["call_id"],
                passed=obj["passed"],
                risk_score=obj["risk_score"],
                violation_codes=tuple(obj["violation_codes"]),
                transcript_digest=obj["redacted_transcript_digest"],
                prev_hash=obj["prev_hash"],
            )
            if obj["entry_hash"] != expected:
                return False, f"Tampered hash at line {idx}"
            prev = obj["entry_hash"]
            count += 1
    return True, f"Verified {count} JSONL ledger entries (head={prev[:12]}...)"
