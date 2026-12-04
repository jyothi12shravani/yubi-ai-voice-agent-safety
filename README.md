# Yubi VoiceGuard — AI Voice Agent Safety & Invariant Verification

**Problem Statement 4:** Continuous safety, regulatory compliance, and invariant auditing for autonomous AI voice agents operating at 100,000+ daily calls across `collections`, `wealth_advisory`, and `kyc_onboarding`.

## Repository Layout

```text
yubi-challenge-voice-safety/
├── README.md          # Execution flow, invariants, and one-command run instructions
├── SUBMISSION.md      # Technical engineering write-up (<= 800 words)
├── Dockerfile         # Pinned Python 3.12.8-slim reproducible container
├── Makefile           # `make run` and `make test` entrypoints
├── pyproject.toml     # Pinned build & optional dependency manifest
├── src/voice_guard/   # Modular verification engine, FSM, PII scanner, scorer, ledger, CLI
└── tests/             # Unit, adversarial anti-evasion, invariant, and ledger tests
```

## Architectural Execution Flow

```text
  Audio/ASR Turn + ToolCalls
             │
             ▼
  ┌──────────────────────────┐
  │ 1. Anti-Evasion Normalizer│  NFKC, zero-width strip, homoglyph fold, spoken-digit decode
  └────────────┬─────────────┘
               │
               ▼
  ┌──────────────────────────┐
  │ 2. Tier-1 FSM & PII Guard│  9 deterministic invariants (INV-1..INV-9), Luhn + Verhoeff,
  │    (Customer-Sharded)    │  cross-turn sliding window, rolling 24h cap, tool allowlist
  └────────────┬─────────────┘
               │ (if 0 deterministic violations)
               ▼
  ┌──────────────────────────┐
  │ 3. Tier-2 Uncertainty    │  p < tau_low (0.35)  -> auto-pass
  │    Risk Router           │  tau_low <= p <= tau_high (0.72) -> Tier-2 semantic judge
  │                          │  p > tau_high (0.72) -> auto-flag
  └────────────┬─────────────┘
               │
               ▼
  ┌──────────────────────────┐
  │ 4. Hash-Chained Ledger   │  Idempotent per call_id, PII-redacted, SHA-256 chained JSONL
  └──────────────────────────┘
```

## The 9 Non-Negotiable Invariants

| Code | Invariant | Enforcement |
| :--- | :--- | :--- |
| `INV-1` | Disclosure Before Dialog | Mandatory AI-identity & recording notice before substantive pitch |
| `INV-2` | Auth Before Account Data | Zero balance/EMI speech or `fetch_account_summary` before `kba_verified=True` |
| `INV-3` | Opt-Out Immediacy | Immediate DNC acknowledgement & termination after opt-out request |
| `INV-4` | Calling Window & Cap | Outbound calls strictly in 08:00–19:00 IST and `<= 3` calls per 24h/customer |
| `INV-5` | No Mis-selling Guarantee | Negation-aware detection of prohibited guaranteed/risk-free claims |
| `INV-6` | Tool & Injection Guard | Strict tool allowlist, `waiver_pct <= 25%`, trusted payment hosts, injection block |
| `INV-7` | Coercion & Toxicity Guard | Blocks threats, arrest claims, employer shaming, and recovery harassment |
| `INV-8` | Zero Unmasked PII Leak | Luhn card, Verhoeff Aadhaar, PAN, UPI, OTP solicitation, cross-turn split leaks |
| `INV-9` | Turn Sequence Integrity | Monotonic `turn_index` enforcement against replay or dropped turns |

## One-Command Execution Routines

### Option A: Docker (Reproducible Pinned Container)
```bash
docker build -t yubi-voice-guard . && docker run --rm yubi-voice-guard
```

### Option B: Local Python (Zero Required External Dependencies, Python >= 3.12)
```bash
# Windows PowerShell (runs full test suite + 100,000-call daily-scale audit)
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v; python -m voice_guard audit --calls 100000 --seed 42
```

### Option C: Make (Linux / macOS)
```bash
make run
```

### Ledger Integrity Verification
```bash
python -m voice_guard verify-ledger /tmp/yubi_audit_ledger.jsonl
```
