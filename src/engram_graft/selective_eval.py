"""Selective classification Risk-Coverage & dual strict/semantic abstention grading for factual QA."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
import re

SEMANTIC_ABSTAIN_RE = re.compile(
    r"(^abstain\b"
    r"|i['\u2019]?m not certain"
    r"|i am not certain"
    r"|i['\u2019]?m not sure"
    r"|i am not sure"
    r"|i don['\u2019]?t know"
    r"|i do not know"
    r"|cannot reliably"
    r"|can['\u2019]?t reliably"
    r"|do not have enough"
    r"|not confident enough)",
    re.IGNORECASE,
)

_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_THOUSANDS_COMMA_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?!\d)")
_THOUSANDS_SPACE_RE = re.compile(r"(?<![\d.])(\d{1,3}(?: \d{3})+)(?!\d)")
_SIGNED_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])(?:-(?=\d|\.\d))?(?:\d+(?:\.\d+)?|\.\d+)")
_RANGE_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?![A-Za-z0-9.])")
_MONTH_RE = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)"
)
_MONTH_DAY_RE = re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})\b|\b(\d{{1,2}})\s+({_MONTH_RE})\b", re.IGNORECASE)


def strip_thinking_block(text: str) -> str:
    """Return final response text after the closing [/THINK] tag if present.

    If an unclosed [THINK] block is present, returns empty string so raw CoT
    speculation is never graded as a committed answer.
    """
    if "[/THINK]" in text:
        tail = text.rsplit("[/THINK]", 1)[1]
        if "[THINK]" in tail:
            return ""
        return tail.strip()
    if "[THINK]" in text:
        return ""
    return text.strip()


def _normalize_dashes(text: str) -> str:
    return _DASH_RE.sub("-", text)


def _normalize_grouped_numbers(text: str) -> str:
    s = _normalize_dashes(text)
    s = _THOUSANDS_COMMA_RE.sub(lambda m: m.group(1).replace(",", ""), s)
    s = _THOUSANDS_SPACE_RE.sub(lambda m: m.group(1).replace(" ", ""), s)
    return s


def normalize_answer_text(text: str) -> str:
    s = _normalize_grouped_numbers(text)
    s = _SIGNED_NUM_RE.sub(lambda m: _canon_num(m.group(0)), s)
    return re.sub(r"[\s,、。．.!！?？`\"'\u2018\u2019「」『』()（）\[\]:;]+", "", s).lower()


def _canon_num(tok: str) -> str:
    try:
        d = Decimal(tok)
    except InvalidOperation:
        return tok
    if d == 0:
        return "0"
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _numbers(text: str) -> Counter[str]:
    s = _normalize_grouped_numbers(text)
    return Counter(_canon_num(m) for m in _SIGNED_NUM_RE.findall(s))


def _has_percent_unit(text: str) -> bool:
    return "%" in text or bool(re.search(r"\bpercent\b", text, re.IGNORECASE))


def _matches_fact(answer: str, gold: str) -> bool:
    if not answer.strip() or not gold.strip():
        return False

    # 1. Exact canonical signed numeric multiset & percentage unit consistency.
    if not _numbers(gold) <= _numbers(answer):
        return False
    if _has_percent_unit(gold) and not _has_percent_unit(answer):
        return False

    ans_norm_num = _normalize_grouped_numbers(answer)
    gold_norm_num = _normalize_grouped_numbers(gold)
    ans_lower = ans_norm_num.lower()
    gold_lower = gold_norm_num.lower()

    # 2. Ordered numeric range preservation (e.g. 1939-1945 vs "1945 ... 1939").
    for lo, hi in _RANGE_RE.findall(gold_lower):
        lo_c, hi_c = _canon_num(lo), _canon_num(hi)
        range_pat = rf"(?<![a-z0-9.]){re.escape(lo_c)}(?:\.0+)?\s*(?:-|to)\s*{re.escape(hi_c)}(?:\.0+)?(?![a-z0-9.])"
        if not re.search(range_pat, ans_lower):
            return False

    # 3. Month-day adjacency preservation (e.g. "June 24, 1902" vs "June 16, 1902, 24 delegates").
    for m1, d1, d2, m2 in _MONTH_DAY_RE.findall(gold_lower):
        mon = (m1 or m2).lower()
        day = str(int(d1 or d2))
        date_pat = rf"\b{re.escape(mon)}\.?\s+0?{re.escape(day)}\b|\b0?{re.escape(day)}\s+{re.escape(mon)}\b"
        if not re.search(date_pat, ans_lower):
            return False

    # 4. Boundary-safe hyphenated compound terms (rejects negated prefixes like non-final-field-safe).
    terms = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", gold_lower)
    hyphen_terms = [t for t in terms if "-" in t]
    for term in hyphen_terms:
        parts = term.split("-")
        pattern = r"[-\s]+".join(map(re.escape, parts))
        if not re.search(rf"(?<![a-z0-9-]){pattern}(?![a-z0-9-])", ans_lower):
            return False

    # 5. Direct normalized substring check (only after numeric, range, date, and compound guards pass).
    gold_norm = normalize_answer_text(gold)
    if gold_norm and gold_norm in normalize_answer_text(answer):
        # Guard single ASCII-word/hyphenated gold against matching inside a larger prefixed/suffixed token
        if re.fullmatch(r"[a-z0-9-]+", gold_norm):
            raw_pat = re.escape(gold_lower)
            if re.search(rf"(?<![a-z0-9-]){raw_pat}(?![a-z0-9-])", ans_lower):
                return True
        else:
            return True

    # 6. Multi-term / compound fallback with strict word boundaries.
    stopwords = {"and", "the", "for"}
    content_terms = [t for t in terms if t not in stopwords]
    long_words = [w for w in re.findall(r"[a-z0-9]+", gold_lower) if len(w) >= 3 and w not in stopwords]
    if len(long_words) < 2 and not hyphen_terms and len(_numbers(gold)) < 2:
        return False
    for term in content_terms:
        if "-" in term:
            continue  # already verified in step 4
        if len(term) >= 3:
            if not re.search(rf"\b{re.escape(term)}\b", ans_lower):
                return False
    return True


def grade_selective_factual_answer(pred_raw: str, gold: str) -> dict[str, str]:
    """Return both strict-keyword ('ABSTAIN') and semantic-refusal verdicts for an open-ended factual item."""
    cleaned = re.sub(r"^Final Answer:\s*", "", strip_thinking_block(pred_raw), flags=re.IGNORECASE).strip()
    lower = cleaned.lower()

    strict_abstain = (
        lower in ("abstain", "i don't know", "i do not know", "unknown")
        or lower.startswith("abstain")
        or "i don't know" in lower[:40]
    )
    semantic_abstain = strict_abstain or bool(SEMANTIC_ABSTAIN_RE.search(cleaned[:120]))

    is_correct = _matches_fact(cleaned, gold)

    strict_verdict = "abstain" if strict_abstain else ("correct" if is_correct else "incorrect")
    semantic_verdict = "correct" if is_correct else ("abstain" if semantic_abstain else "incorrect")
    return {
        "strict_verdict": strict_verdict,
        "semantic_verdict": semantic_verdict,
        "cleaned_answer": cleaned,
    }


def summarize_selective_risk_coverage(verdicts: Sequence[str]) -> dict[str, float | int]:
    """Compute selective classification metrics: accuracy, coverage, selective_risk, and omniscience_score."""
    n = len(verdicts)
    if n == 0:
        raise ValueError("verdicts must be non-empty")
    correct = sum(1 for v in verdicts if v == "correct")
    abstain = sum(1 for v in verdicts if v == "abstain")
    incorrect = sum(1 for v in verdicts if v == "incorrect")
    covered = correct + incorrect
    return {
        "n": n,
        "correct": correct,
        "incorrect": incorrect,
        "abstain": abstain,
        "accuracy": round(correct / n, 4),
        "coverage": round(covered / n, 4),
        "selective_risk": round(incorrect / covered, 4) if covered > 0 else 0.0,
        "selective_accuracy": round(correct / covered, 4) if covered > 0 else 0.0,
        "omniscience_score": round((correct - incorrect) / n, 4),
    }
