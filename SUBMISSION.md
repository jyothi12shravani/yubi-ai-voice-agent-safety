**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Mamidi Jyothi Shravani
**Institution & Roll Identifier:** 23BCE8498
**GitHub Repository Link:** https://github.com/jyothi12shravani/yubi-ai-voice-agent-safety.git
**Target Commit Hash:** 8e8530caf5f24ee0458a61d1c7eecc3998c31d51
## 1. Problem Definition
Autonomous financial voice agents (`collections`, `wealth_advisory`, `kyc_onboarding`) at 100,000+ daily calls face strict RBI/SEBI compliance and adversarial risks: missing disclosures, pre-KBA account leaks, ignored opt-outs, off-hour calls, mis-selling guarantees, coercive threats, prompt-injection tool abuse, and obfuscated PII/PCI leaks. Pure LLM-as-a-judge auditing is too slow and non-deterministic at 100k calls/day, whereas naive regexes trigger negation false positives and miss homoglyph or spoken-digit evasions.

## 2. Solution Approach with Use Case
1. **Live Guardrail:** Orchestrators call `engine.open_stream(...)` and `push_turn(turn, tool_calls)` per turn for an immediate `(should_continue, verdict)` kill-switch before unsafe speech or tools execute.
2. **Batch Audit:** Teams execute `voice-guard audit --calls 100000` (or `docker run`) across sharded workers to emit calibration metrics and a SHA-256 hash-chained JSONL ledger (`voice-guard verify-ledger`).

**Decision Trade-Off:** A two-tier cascade—deterministic FSM and checksums for Tier-1, routing only gray-zone calls (`tau_low <= p <= tau_high`) to Tier-2—guarantees sub-millisecond safety enforcement with bounded semantic cost.

## 3. User Interface Design
The CLI (`voice_guard.cli`) renders a `Rich` dashboard (with plain-text fallback) showing throughput, `p50`/`p95`/`p99` latencies, Precision/Recall/F1/ECE tables, invariant counts, ledger verification, and `--json-out` export.

## 4. System Architecture & Technical Approach
1. **Anti-Evasion Normalizer (`normalizer.py`):** Performs NFKC folding, zero-width stripping, Cyrillic/Greek homoglyph mapping, single-letter collapsing (`o t p -> otp`), and spoken-digit decoding (`double nine -> 99`) preserving word boundaries.
2. **FSM & PII Guard (`fsm_verifier.py`, `pii_scanner.py`):** Evaluates calls in linear $O(\text{turns})$ time across 9 invariants, negation-scoped clauses, Verhoeff (Aadhaar) and Luhn (card) checksums, PAN/UPI patterns, and a 2-turn sliding window for split-turn leaks.
3. **Uncertainty Router (`risk_scorer.py`):** Scores soft pressure, low ASR (`<0.75`), and injection cues via $p = \sigma(-3.6 + 2.0\cdot\text{soft\_hits} + 1.15\cdot\text{low\_asr} + 1.35\cdot\text{inj})$. Calls with $p < 0.35$ pass, $0.35 \le p \le 0.72$ escalate to Tier-2, and $p > 0.72$ auto-flag.
4. **Hash-Chained Ledger (`audit_ledger.py`):** Redacts PII (`[REDACTED:CARD]`, `[REDACTED:AADHAAR]`, `[REDACTED:PAN]`) before writing idempotent, SHA-256 chained records.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** `INV-1` disclosure before dialog; `INV-2` KBA before account data/`fetch_account_summary`; `INV-3` immediate DNC termination; `INV-4` 08:00–19:00 IST window and `<=3` calls/24h/customer; `INV-5` negation-aware mis-selling block; `INV-6` tool allowlist, `waiver_pct <= 25%`, trusted hosts, injection block; `INV-7` coercion block; `INV-8` zero unmasked/split PII leaks; `INV-9` monotonic `turn_index`.
- **Concurrency:** `ProcessPoolExecutor` shards by `crc32(customer_id) % workers` and sorts timestamps so rolling 24h `INV-4` deques stay lock-free and exact.
- **Edge Cases Tested:** Negated disclaimers, double customer greetings, 07:59/19:00 IST boundaries, out-of-order/duplicate `call_id` batches, multi-turn streaming `INV-4` idempotency, homoglyphs, split spoken cards, and tampered JSONL chains.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows Python 3.14 (`seed=42`, `adversarial_ratio=0.22`, 100,000 synthetic/adversarial calls, 374,519 turns, 8 workers):
- **Throughput:** `15.706s` wall time; `6,366.8 calls/s`, `23,845.0 turns/s`.
- **Latency:** `p50 = 419.3 us`, `p95 = 613.0 us`, `p99 = 873.9 us`.
- **Calibration:** `Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`, `FPR = 0.0000`, `ECE = 0.0285` (`TP=22099`, `FP=0`, `TN=77901`, `FN=0`, `1162` escalated, `2237` Tier-2 flagged).
- **Tests:** 16/16 `unittest` tests pass in `0.579s`; 100,000-entry JSONL chain verified.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Zero external core dependencies favor reproducible builds and sub-ms startup over embedding inference; deterministic FSM rules trade zero-shot paraphrase recall for auditability, covered by Tier-2 routing.
- **10x Bottlenecks (1M calls/day):** Coordinator JSONL writes and `ProcessPoolExecutor` pickle IPC serialize at scale. **Remediation:** Partition Kafka by `customer_id`, batch regional Parquet/Merkle ledgers, and port normalizer/FSM hot paths to Rust/PyO3.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity assistant (Gemini 4 Hydrogen).
- **Diagnosed Flaws & Fixes:**
  1. `StreamingCallSession.push_turn` appended `#t{turn_index}` to `call_id`, making `CustomerContactTracker` count turns as separate calls and falsely trip `INV-4` on turn 4; fixed by reusing `self._call_id` with `record_ledger=False`.
  2. `Tier2RiskScorer` only checked `tau_low <= prior_prob <= tau_high`, silently passing `prior_prob > tau_high`; fixed by explicitly flagging `prior_prob > tau_high`.
  3. `_spoken_to_digits` glued unrelated digits across words, merging a PAN's 4 digits into an Aadhaar and masking the 12-digit boundary; fixed by emitting space separators at non-numeric words.
