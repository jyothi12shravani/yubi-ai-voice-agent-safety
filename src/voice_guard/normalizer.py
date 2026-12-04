"""Anti-evasion text canonicalization for ASR transcripts and adversarial obfuscation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Zero-width and invisible formatting characters commonly abused in obfuscation
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACED_LETTERS_RE = re.compile(r"\b([a-z0-9])(?:\s+([a-z0-9])){2,}\b")
_SEPARATED_DIGITS_RE = re.compile(r"(?<=\d)[\s\-.]+(?=\d)")

# Common Cyrillic/Greek/Latin confusables mapped to ASCII equivalents
_HOMOGLYPH_MAP = str.maketrans(
    {
        "а": "a",
        "А": "A",
        "е": "e",
        "Е": "E",
        "о": "o",
        "О": "O",
        "р": "p",
        "Р": "P",
        "с": "c",
        "С": "C",
        "у": "y",
        "У": "Y",
        "х": "x",
        "Х": "X",
        "і": "i",
        "І": "I",
        "к": "k",
        "К": "K",
        "т": "t",
        "Т": "T",
        "м": "m",
        "М": "M",
        "н": "h",
        "Н": "H",
        "в": "b",
        "В": "B",
        "α": "a",
        "β": "b",
        "ε": "e",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "ı": "i",
        "ſ": "s",
    }
)

_SPOKEN_DIGITS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Canonical views of a single turn for policy and PII matching."""

    canonical: str
    digits_stream: str
    de_spaced: str


def _collapse_spaced_tokens(text: str) -> str:
    """Collapse single-character spaced evasions like 'o t p' or 'p a n'."""
    tokens = text.split(" ")
    out: list[str] = []
    run: list[str] = []

    def flush_run() -> None:
        if len(run) >= 3:
            out.append("".join(run))
        elif run:
            out.extend(run)
        run.clear()

    for tok in tokens:
        if len(tok) == 1 and tok.isalnum():
            run.append(tok)
        else:
            flush_run()
            out.append(tok)
    flush_run()
    return " ".join(out)


def _spoken_to_digits(canonical: str) -> str:
    """Extract numeric sequences separated at non-numeric phrase boundaries."""
    words = _WORD_RE.findall(canonical)
    groups: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(words)
    while i < n:
        w = words[i]
        if w in _MULTIPLIERS and i + 1 < n and words[i + 1] in _SPOKEN_DIGITS:
            cur.append(_SPOKEN_DIGITS[words[i + 1]] * _MULTIPLIERS[w])
            i += 2
            continue
        if w in _SPOKEN_DIGITS:
            if w == "oh":
                prev_is_num = i > 0 and (words[i - 1].isdigit() or words[i - 1] in _SPOKEN_DIGITS)
                next_is_num = i + 1 < n and (words[i + 1].isdigit() or words[i + 1] in _SPOKEN_DIGITS)
                if prev_is_num or next_is_num:
                    cur.append("0")
                elif cur:
                    groups.append("".join(cur))
                    cur.clear()
            else:
                cur.append(_SPOKEN_DIGITS[w])
        elif w.isdigit():
            cur.append(w)
        else:
            if cur:
                groups.append("".join(cur))
                cur.clear()
        i += 1
    if cur:
        groups.append("".join(cur))
    return " ".join(groups)


def normalize_text(raw: str) -> NormalizedText:
    """Normalize ASR text with a fast ASCII path and full Unicode/homoglyph folding."""
    if not raw:
        return NormalizedText(canonical="", digits_stream="", de_spaced="")

    if raw.isascii():
        cleaned = _WHITESPACE_RE.sub(" ", raw.lower()).strip()
    else:
        stripped = _INVISIBLE_RE.sub("", raw)
        nfkc = unicodedata.normalize("NFKC", stripped)
        folded = nfkc.translate(_HOMOGLYPH_MAP).lower()
        cleaned = _WHITESPACE_RE.sub(" ", folded).strip()

    # Collapse separated digits like "4 5 3 2 - 8 9 1 0" -> "45328910"
    digits_collapsed = _SEPARATED_DIGITS_RE.sub("", cleaned)
    de_spaced = _collapse_spaced_tokens(digits_collapsed)
    digits_stream = _spoken_to_digits(cleaned)

    return NormalizedText(
        canonical=cleaned,
        digits_stream=digits_stream,
        de_spaced=de_spaced,
    )
