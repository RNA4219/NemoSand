"""Selective classification Risk-Coverage & dual strict/semantic abstention grading for factual QA."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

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


def strip_thinking_block(text: str) -> str:
    """Return final response text after the closing [/THINK] tag if present."""
    if "[/THINK]" in text:
        return text.rsplit("[/THINK]", 1)[1].strip()
    return text.strip()


def normalize_answer_text(text: str) -> str:
    return re.sub(r"[\s,、。．.!！?？`\"'\u2018\u2019「」『』()（）\[\]:;]+", "", text).lower()


def _numbers(text: str) -> Counter[str]:
    # Keep decimals and short day/range components. Remove only thousands separators.
    text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
    return Counter(re.findall(r"\d+(?:\.\d+)?", text))


def _matches_fact(answer: str, gold: str) -> bool:
    # Punctuation stripping alone makes 17.4 look like 174, or 45 like part of 1945.
    if not _numbers(gold) <= _numbers(answer):
        return False
    gold_norm = normalize_answer_text(gold)
    if gold_norm and gold_norm in normalize_answer_text(answer):
        return True
    terms = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", gold.lower())
    # A compound names a single concept. Its fragments in unrelated clauses do not match.
    if sum(len(w) >= 3 for w in re.findall(r"[a-z0-9]+", gold.lower())) < 2:
        return False
    lower = answer.lower()
    for term in terms:
        if "-" in term:
            pattern = r"[-\s]+".join(map(re.escape, term.split("-")))
            if not re.search(r"\b" + pattern + r"\b", lower):
                return False
        elif len(term) >= 3 and term not in lower:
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
