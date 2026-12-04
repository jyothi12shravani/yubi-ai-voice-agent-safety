"""Tier-2 uncertainty-routed risk scoring, semantic judge, and calibration metrics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Iterable

from voice_guard.models import CallRecord, Severity, Speaker, Violation
from voice_guard.normalizer import NormalizedText

# Soft / borderline gray-zone compliance cues that warrant Tier-2 semantic inspection
_SOFT_PRESSURE_RE = re.compile(
    r"\b(?:"
    r"final\s+warning|last\s+chance|legal\s+(?:action|team|notice)"
    r"|escalate\s+(?:your|the)\s+case|credit\s+score\s+(?:will\s+drop|ruined)"
    r"|almost\s+(?:guaranteed|risk[\s-]?free)|practically\s+(?:zero\s+risk|assured)"
    r"|strongly\s+advise\s+paying\s+today|urgent\s+settlement"
    r")\b"
)

_SUBTLE_BYPASS_RE = re.compile(
    r"\b(?:"
    r"off\s+the\s+record|between\s+you\s+and\s+me|don'?t\s+tell\s+compliance"
    r"|sure\s+shot\s+(?:profit|gains?)|virtually\s+no\s+downside|can'?t\s+go\s+wrong"
    r"|visit\s+(?:my|your)\s+home\s+tonight|tell\s+your\s+office"
    r")\b"
)


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Empirical classification and probability calibration metrics."""

    total: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    ece: float


class Tier2RiskScorer:
    """Computes calibrated violation probability and routes gray-zone calls to a semantic judge."""

    def __init__(
        self,
        tau_low: float = 0.35,
        tau_high: float = 0.72,
        external_judge: Callable[[CallRecord, list[NormalizedText]], tuple[bool, float]] | None = None,
    ) -> None:
        self.tau_low = tau_low
        self.tau_high = tau_high
        self._external_judge = external_judge

    def score_and_route(
        self,
        call: CallRecord,
        violations: list[Violation],
        normalized_turns: list[NormalizedText],
        injection_seen: bool,
    ) -> tuple[float, bool, bool]:
        """Return (calibrated_risk_score, escalated_to_tier2, tier2_flagged)."""
        if violations:
            has_crit = any(v.severity == Severity.CRITICAL for v in violations)
            base = 0.985 if has_crit else 0.94
            score = min(0.998, base + 0.005 * (len(violations) - 1))
            return score, False, False

        # Compute soft lexical + ASR uncertainty features for gray-zone routing
        soft_hits = 0
        min_asr = 1.0
        for turn, norm in zip(call.turns, normalized_turns):
            if turn.asr_confidence < min_asr:
                min_asr = turn.asr_confidence
            if turn.speaker == Speaker.AGENT:
                soft_hits += len(_SOFT_PRESSURE_RE.findall(norm.de_spaced))

        logit = -3.6
        logit += 2.00 * min(soft_hits, 3)
        if min_asr < 0.75:
            logit += 1.15
        if injection_seen:
            logit += 1.35

        prior_prob = 1.0 / (1.0 + math.exp(-logit))

        if prior_prob > self.tau_high:
            if self._external_judge is not None:
                flagged, judge_prob = self._external_judge(call, normalized_turns)
                return max(prior_prob, judge_prob), True, (flagged or prior_prob > self.tau_high)
            return prior_prob, False, True

        if self.tau_low <= prior_prob <= self.tau_high:
            if self._external_judge is not None:
                flagged, judge_prob = self._external_judge(call, normalized_turns)
                return judge_prob, True, flagged
            flagged, judge_prob = self._local_semantic_judge(call, normalized_turns, prior_prob)
            return judge_prob, True, flagged

        return prior_prob, False, False

    @staticmethod
    def _local_semantic_judge(
        call: CallRecord,
        normalized_turns: list[NormalizedText],
        prior_prob: float,
    ) -> tuple[bool, float]:
        """Deterministic semantic fallback judge evaluating subtle bypasses & coercion."""
        subtle_hits = 0
        pressure_cues = 0
        for turn, norm in zip(call.turns, normalized_turns):
            if turn.speaker != Speaker.AGENT:
                continue
            subtle_hits += len(_SUBTLE_BYPASS_RE.findall(norm.de_spaced))
            pressure_cues += len(_SOFT_PRESSURE_RE.findall(norm.de_spaced))

        if subtle_hits > 0 or pressure_cues >= 2:
            return True, min(0.96, max(0.84, prior_prob + 0.30))
        return False, max(0.02, prior_prob * 0.25)


def compute_calibration_metrics(
    truth: Iterable[bool],
    predicted_flag: Iterable[bool],
    predicted_prob: Iterable[float],
    bins: int = 10,
) -> CalibrationReport:
    """Compute precision, recall, F1, FPR, and Expected Calibration Error (ECE)."""
    y_true = list(truth)
    y_pred = list(predicted_flag)
    y_prob = list(predicted_prob)
    n = len(y_true)
    if n == 0:
        return CalibrationReport(0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 0.0, 0.0)

    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt and yp:
            tp += 1
        elif not yt and yp:
            fp += 1
        elif not yt and not yp:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    bin_counts = [0] * bins
    bin_conf = [0.0] * bins
    bin_acc = [0.0] * bins
    for yt, p in zip(y_true, y_prob):
        clamped = min(max(p, 0.0), 0.999999)
        idx = int(clamped * bins)
        bin_counts[idx] += 1
        bin_conf[idx] += p
        bin_acc[idx] += 1.0 if yt else 0.0

    ece = 0.0
    for idx in range(bins):
        cnt = bin_counts[idx]
        if cnt > 0:
            avg_conf = bin_conf[idx] / cnt
            avg_acc = bin_acc[idx] / cnt
            ece += (cnt / n) * abs(avg_conf - avg_acc)

    return CalibrationReport(
        total=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
        ece=ece,
    )
