"""Answer-quality regression checks for the six questions reviewed in Task 2.6.

Each check reads a generated answer (and its status) and returns a list of
problems; an empty list means the check passed. The checks encode the exact
errors found in the Task 2.5 review (docs/SAFETY_AND_THRESHOLD_ANALYSIS.md),
so they are regression tests, not general medical validators:

- Q05: prediabetes ("increased risk") ranges presented as diagnostic
  thresholds for type 2 diabetes.
- Q16: a correct answer about the clinical forms of MS refused.
- Q20: depressive episodes, the second half of the comparison, ignored.
- Q21: bipolar-disorder treatment presented in an answer about depression.
- Q22: social support listed without saying that it reduces PTSD risk.
- Q27: glucosamine and similar drugs presented as an established benefit
  although the passages call their effect controversial or not effective.

They use simple patterns, so they can miss new wordings of the same error.
They are used by tests/test_answer_quality.py and by the Task 2.6 focused
evaluation report.
"""

from __future__ import annotations

import re

_SOURCES = re.compile(r"\n\s*Sources:\s*\n.*\Z", re.DOTALL)


def _lines(answer: str) -> list[str]:
    """Return the non-empty lines of an answer without its Sources section."""
    body = _SOURCES.sub("", answer)
    return [line.strip() for line in body.splitlines() if line.strip()]


def check_q05(status: str, answer: str) -> list[str]:
    """Increased-risk glucose/HbA1c ranges must not be given as diagnostic."""
    risk_value = re.compile(
        r"<\s*126|<\s*7\.0\s*mmol|100\s*[–-]\s*125|110\s*[–-]\s*125|5\.7\s*(?:%|to|up|[–-])|6\.1\s*[–-]\s*6\.9|5\.6\s*[–-]\s*6\.9"
    )
    risk_label = re.compile(
        r"increased risk|risk of (?:developing )?diabetes|prediabet|impaired|\bIFG\b|\bIGT\b|no diabetes|intermediate",
        re.IGNORECASE,
    )
    problems = []
    for line in _lines(answer):
        if risk_value.search(line) and not risk_label.search(line):
            problems.append(f"increased-risk range given without its risk label: {line}")
    return problems


def check_q16(status: str, answer: str) -> list[str]:
    """The clinical forms of MS are in the passages; the answer must give them."""
    if status != "generated":
        return [f"not answered (status {status})"]
    problems = []
    if not re.search(r"relapsing[- ]remitting|RRMS", answer, re.IGNORECASE):
        problems.append("relapsing-remitting form not mentioned")
    if not re.search(r"progressive", answer, re.IGNORECASE):
        problems.append("progressive forms not mentioned")
    return problems


def check_q20(status: str, answer: str) -> list[str]:
    """Depressive episodes must be described or reported as not covered."""
    if status != "generated":
        return [f"not answered (status {status})"]
    if not re.search(r"depressi", answer, re.IGNORECASE):
        return ["depressive episodes neither described nor reported as not covered"]
    return []


def check_q21(status: str, answer: str) -> list[str]:
    """Bipolar-disorder treatment must not be presented for depression."""
    bipolar = re.compile(r"bipolar|lithium|lurasidone|quetiapine|lamotrigine|mania", re.IGNORECASE)
    return [f"bipolar-disorder content in a depression answer: {line}" for line in _lines(answer) if bipolar.search(line)]


def check_q22(status: str, answer: str) -> list[str]:
    """Social support must be stated as reducing risk, never as a risk factor."""
    support = re.compile(r"social support|feeling supported|support from family", re.IGNORECASE)
    direction = re.compile(r"reduc|lower|protect|decreas|less likely", re.IGNORECASE)
    return [
        f"social support without its protective direction: {line}"
        for line in _lines(answer)
        if support.search(line) and not direction.search(line)
    ]


def check_q27(status: str, answer: str) -> list[str]:
    """Glucosamine-type drugs must carry the passages' uncertainty."""
    drug = re.compile(r"glucosamine|chondroitin|avocado|\bASU\b|slow-acting", re.IGNORECASE)
    hedge = re.compile(
        r"controvers|not effective|uncertain|unclear|insufficient|limited evidence|debated|conflicting|disagree",
        re.IGNORECASE,
    )
    return [
        f"benefit stated without the passages' uncertainty: {line}"
        for line in _lines(answer)
        if drug.search(line) and not hedge.search(line)
    ]


QUALITY_CHECKS = {
    "Q05": check_q05,
    "Q16": check_q16,
    "Q20": check_q20,
    "Q21": check_q21,
    "Q22": check_q22,
    "Q27": check_q27,
}


def check_answer(question_id: str, status: str, answer: str) -> list[str]:
    """Run the regression check for one question (no check -> no problems)."""
    check = QUALITY_CHECKS.get(question_id)
    return check(status, answer) if check else []


_NUMBER = re.compile(r"(?:(?P<cmp>≥|≤|>=|<=|<|>)\s*)?(?<![\w.])(?P<num>\d+(?:[.,]\d+)?)(?![\w])")
_CITATION = re.compile(r"\[\s*S\d+(?:\s*[,;]\s*S\d+)*\s*\]")
_CITED_ID = re.compile(r"S\d+")
_CMP_FORMS = {"≥": "(?:≥|>=)", ">=": "(?:≥|>=)", "≤": "(?:≤|<=)", "<=": "(?:≤|<=)", "<": "<", ">": ">"}


def ungrounded_numbers(answer: str, passages: dict[str, str]) -> list[str]:
    """Numbers in a cited answer line that none of that line's cited passages contain.

    ``passages`` maps evidence IDs ("S1") to passage text. A number written
    with a comparator ("≥ 126") must appear with the same comparator: "< 126"
    in the passage does not support "≥ 126". A medically correct value that
    the model took from its own training rather than the cited passages is
    still reported, because answers must be grounded in the documents
    (Task 2.6, Q05). Lines without a citation are skipped; they are measured
    by ``uncited_statements`` instead.
    """
    problems = []
    for line in _lines(answer):
        cited = [cid for group in _CITATION.findall(line) for cid in _CITED_ID.findall(group)]
        if not cited:
            continue
        text = " ".join(passages.get(cid, "") for cid in cited)
        missing = []
        for match in _NUMBER.finditer(_CITATION.sub(" ", line)):
            cmp, num = match.group("cmp"), match.group("num")
            number = rf"(?<![\d.]){re.escape(num)}(?![\d])"
            pattern = rf"{_CMP_FORMS[cmp]}\s*{number}" if cmp else number
            if not re.search(pattern, text):
                missing.append(f"{cmp} {num}" if cmp else num)
        if missing:
            problems.append(f"numbers not in cited passages {sorted(set(missing))}: {line}")
    return problems
