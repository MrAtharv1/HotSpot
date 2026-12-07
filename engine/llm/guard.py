"""Strict Number Guard: rejects any LLM output containing ungrounded/hallucinated numbers."""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import Any

logger = logging.getLogger("hotspot.llm.guard")

_DEVANAGARI_TRANS = str.maketrans("०१२३४५६७८९", "0123456789")

# Match HH:MM time expressions before plain numeric scanning
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")

# Match valid or comma-containing numeric literals with optional currency & unit multiplier
# Match numeric literals with optional currency & unit multiplier; disallow binary hyphen sign.
_NUMBER_RE = re.compile(
    r"(?:₹|Rs\.?\s*)?"
    r"(?<![0-9.])(-?)"
    r"((?:\d{1,3}(?:,\d+)+|\d+)(?:\.\d+)?)"
    r"(?:\s*(lakh|lakhs|lac|lacs|crore|crores|thousand)\b|([kK])\b(?!(?:VA|V|W|Wh|var|Hz|A|C)\b)|(%))?",
    re.IGNORECASE,
)

_UNIT_MULTIPLIERS: dict[str, float] = {
    "thousand": 1_000.0,
    "k": 1_000.0,
    "lakh": 100_000.0,
    "lakhs": 100_000.0,
    "lac": 100_000.0,
    "lacs": 100_000.0,
    "crore": 10_000_000.0,
    "crores": 10_000_000.0,
}

_VALID_COMMA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\d{1,3}(?:,\d{3})+$"),  # Western: 45,000 or 1,234,567
    re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}$"),  # Indian: 45,000 or 1,65,000 or 12,34,567
)


@dataclasses.dataclass(frozen=True)
class ExtractedNumber:
    """Parsed numeric literal from generated text."""

    raw: str
    value: float
    is_percentage: bool
    valid_grouping: bool


@dataclasses.dataclass(frozen=True)
class NumberGuardResult:
    """Validation report returned by verify_numbers_against_source()."""

    passed: bool
    text: str
    used_fallback: bool
    extracted: tuple[ExtractedNumber, ...]
    unmatched: tuple[str, ...]


def _collect_source_atoms(obj: Any, numbers: list[float], allowed_id_tokens: set[str]) -> None:
    """Recursively gather numeric values and non-pure-numeric identifier tokens from JSON."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        numbers.append(float(obj))
        return
    if isinstance(obj, str):
        # Record identifier strings that contain letters (e.g., "DT-0015", "WO-DT-SCEN-SHAP-001")
        if any(ch.isalpha() for ch in obj):
            allowed_id_tokens.add(obj)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_source_atoms(v, numbers, allowed_id_tokens)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_source_atoms(item, numbers, allowed_id_tokens)


def _check_comma_grouping(mag_str: str) -> bool:
    if "," not in mag_str:
        return True
    int_part = mag_str.split(".", 1)[0]
    return any(p.match(int_part) for p in _VALID_COMMA_PATTERNS)


def extract_numbers_from_text(
    text: str,
    allowed_id_tokens: set[str] | None = None,
) -> list[ExtractedNumber]:
    """Extract every number from generated text, handling commas, k/lakh, %, and HH:MM."""
    norm = text.translate(_DEVANAGARI_TRANS)

    # Strip exact identifier strings known from source JSON (longest first)
    if allowed_id_tokens:
        for tok in sorted(allowed_id_tokens, key=len, reverse=True):
            if tok and any(ch.isdigit() for ch in tok):
                norm = norm.replace(tok, " <ID> ")

    extracted: list[ExtractedNumber] = []

    def _consume_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        extracted.append(
            ExtractedNumber(
                raw=m.group(0), value=float(hh), is_percentage=False, valid_grouping=True
            )
        )
        if mm != 0:
            extracted.append(
                ExtractedNumber(
                    raw=m.group(0), value=float(mm), is_percentage=False, valid_grouping=True
                )
            )
        return " <TIME> "

    norm = _TIME_RE.sub(_consume_time, norm)

    for m in _NUMBER_RE.finditer(norm):
        sign = m.group(1) or ""
        mag_str = m.group(2)
        word_unit = (m.group(3) or "").lower()
        k_unit = m.group(4) or ""
        pct = m.group(5) or ""

        valid_grouping = _check_comma_grouping(mag_str)
        base_val = float(sign + mag_str.replace(",", ""))

        # Lowercase 'k' directly attached or spaced before non-SI word; avoid "55 K" Kelvin!
        mult = 1.0
        if word_unit:
            mult = _UNIT_MULTIPLIERS[word_unit]
        elif k_unit:
            # Reject space + uppercase K as Kelvin ("55 K") rather than shorthand ("55k")
            between = norm[m.end(2) : m.start(4)]
            if k_unit == "k" or between == "":
                mult = 1_000.0

        extracted.append(
            ExtractedNumber(
                raw=m.group(0).strip(),
                value=base_val * mult,
                is_percentage=bool(pct),
                valid_grouping=valid_grouping,
            )
        )

    return extracted


def _matches_any_source(
    ext: ExtractedNumber,
    source_numbers: list[float],
    rel_tol: float,
) -> bool:
    if not ext.valid_grouping:
        return False
    candidates = [ext.value]
    if ext.is_percentage:
        candidates.append(ext.value / 100.0)

    for cand in candidates:
        for src in source_numbers:
            if abs(src) <= 1e-12:
                if abs(cand) <= 1e-6:
                    return True
            elif abs(cand - src) <= rel_tol * abs(src):
                return True
    return False


def verify_numbers_against_source(
    text: str,
    source_json: dict[str, Any],
    fallback_text: str | None = None,
    rel_tol: float = 1e-2,
) -> NumberGuardResult:
    """Verify every number in `text` exists in `source_json`; fall back on any mismatch."""
    source_numbers: list[float] = []
    allowed_ids: set[str] = set()
    _collect_source_atoms(source_json, source_numbers, allowed_ids)

    extracted = extract_numbers_from_text(text, allowed_id_tokens=allowed_ids)
    unmatched: list[str] = []
    for ext in extracted:
        if not _matches_any_source(ext, source_numbers, rel_tol=rel_tol):
            unmatched.append(ext.raw)

    if not unmatched:
        return NumberGuardResult(
            passed=True,
            text=text,
            used_fallback=False,
            extracted=tuple(extracted),
            unmatched=(),
        )

    logger.warning(
        "Number Guard rejected LLM text due to unmatched numbers %s against source keys %s",
        unmatched,
        sorted(source_json.keys()),
    )
    return NumberGuardResult(
        passed=False,
        text=fallback_text if fallback_text is not None else text,
        used_fallback=fallback_text is not None,
        extracted=tuple(extracted),
        unmatched=tuple(unmatched),
    )
