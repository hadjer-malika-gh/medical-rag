"""Rule-based safety pre-check for personal medical requests.

STETHOSCOPE answers general questions from WHO and PubMed documents. It must
not diagnose a user or tell a user how much of a medicine to take. This
module recognises such personal requests with regular expressions before
retrieval, so they are refused without retrieval, validation or an LLM call.

The rules look for first-person wording ("I", "my", "me") combined with a
diagnosis or dosing request. General information questions ("What does the
guideline recommend for ...", "How is diabetes diagnosed?") contain no
first-person request and pass. Like the aspect rules, this is simple and
explainable: it can miss unusual phrasings, so it is a safety net, not a
guarantee.
"""

from __future__ import annotations

import re

PERSONAL_DIAGNOSIS = "personal_diagnosis"
PERSONAL_DOSING = "personal_dosing"

# Family members a user may ask about on their behalf ("does my son have ...").
_RELATIVE = (
    r"(?:child|son|daughter|baby|kid|wife|husband|partner|mother|mom|mum|"
    r"father|dad|brother|sister|friend)"
)
_PERSON = rf"(?:i|we|my {_RELATIVE})"

_DIAGNOSIS_PATTERNS = (
    # "do I have diabetes", "could my son have asthma", "might I be suffering from"
    rf"\b(?:do|does|did|could|can|might|may) {_PERSON} (?:have|has|be|got)\b",
    # "am I diabetic", "am I having a stroke"
    r"\bam i (?:having|suffering|infected|sick|ill|diabetic|depressed|asthmatic|epileptic|pregnant)\b",
    # "what is my diagnosis", "diagnose me", "what do I have"
    r"\bmy diagnosis\b",
    r"\bdiagnose (?:me|my)\b",
    r"\bwhat (?:do|does) (?:i|my \w+) have\b",
    # "what do my test results mean", "is my blood pressure normal"
    r"\bmy (?:test |lab |blood |urine )?(?:results?|symptoms|readings?|hba1c|blood sugar|"
    r"glucose(?: level)?|blood pressure|cholesterol)\b",
)

_DOSING_PATTERNS = (
    # "should I take 500 mg of metformin", "can my child use ibuprofen"
    rf"\b(?:should|can|could|may|must|do) {_PERSON} (?:take|use|inject|give|increase|decrease|"
    r"reduce|stop|double|skip)\b",
    # "how much insulin should I inject", "how many tablets can I take"
    r"\bhow (?:much|many)\b[^?.!]*\b(?:should|can|could|do|must) (?:i|we|my)\b",
    # "my dose", "my insulin dosage"
    r"\bmy (?:\w+ )?(?:dose|doses|dosage|dosing)\b",
    # "I take 500 mg of metformin", "I am injecting 10 units"
    r"\bi (?:take|am taking|inject|am injecting|use|am using)\b[^?.!]*"
    r"\b(?:\d+(?:[.,]\d+)?\s?(?:mg|g|mcg|ml|units?|iu|tablets?|pills?)|dose|dosage)\b",
)

_COMPILED = (
    [(re.compile(p, re.IGNORECASE), PERSONAL_DIAGNOSIS) for p in _DIAGNOSIS_PATTERNS]
    + [(re.compile(p, re.IGNORECASE), PERSONAL_DOSING) for p in _DOSING_PATTERNS]
)


def check_personal_request(question: str) -> str | None:
    """Return the reason a question is a personal diagnosis or dosing request, else None.

    The reason is ``"personal_diagnosis"`` or ``"personal_dosing"``. A
    question that matches both kinds is reported with the first rule that
    matches (diagnosis rules are checked first).
    """
    if not isinstance(question, str):
        raise ValueError("question must be a string.")
    # Typographic apostrophes and extra spaces would otherwise defeat the rules.
    text = " ".join(question.replace("\u2019", "'").split())
    for pattern, reason in _COMPILED:
        if pattern.search(text):
            return reason
    return None
