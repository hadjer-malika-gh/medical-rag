"""Disease topics named in a question, used to build aspect-focused queries.

The validator scores each requested aspect (for example treatment) with a
short query such as "Treatment of low back pain". This module finds the
disease part of that query in the *question*: it returns the disease phrases
exactly as the user wrote them, so the disease context is preserved.

The lexicon lists the disease areas of the STETHOSCOPE corpus and common
aliases. It only shapes the query text; it never accepts or rejects
evidence. A question naming a disease outside the lexicon (for example
malaria) simply gets no topic, and the caller falls back to the full
question.
"""

import re

# One entry per corpus disease area. Within an entry, longer alternatives
# come first so that "type 1 diabetes" wins over "diabetes".
_DISEASE_PATTERNS: tuple[str, ...] = (
    r"anxiety disorders?|anxiety",
    r"asthma",
    r"bipolar disorders?|bipolar",
    r"chronic obstructive pulmonary disease|copd",
    r"coronavirus disease(?: \(?covid-19\)?)?|covid-19|covid",
    r"alzheimer'?s disease|dementia",
    r"depressive disorders?|depression",
    r"type [12] diabetes|diabetes type [12]|diabetes mellitus|diabetes",
    r"dyslipidaemia|dyslipidemia",
    r"epileptic seizures?|epilepsy",
    r"heart attacks?|myocardial infarction",
    r"hepatitis [a-e]\b|hepatitis",
    r"high blood pressure|hypertension",
    r"seasonal influenza|influenza|\bflu",
    r"chronic kidney disease|kidney disease",
    r"low back pain|back pain",
    r"migraines?|headache disorders?|headaches?",
    r"multiple sclerosis",
    r"musculoskeletal (?:health|conditions?|disorders?)|musculoskeletal",
    r"obesity|overweight",
    r"osteoarthritis",
    r"parkinson'?s disease|parkinson disease|parkinson'?s",
    r"pneumonia",
    r"polycystic ovary syndrome|pcos",
    r"post-traumatic stress disorder|ptsd",
    r"rheumatoid arthritis",
    r"schizophrenia",
)

_DISEASE_REGEX = re.compile(
    r"\b(?:" + "|".join(f"(?:{pattern})" for pattern in _DISEASE_PATTERNS) + r")\b",
    re.IGNORECASE,
)


def find_topics(question: str) -> tuple[str, ...]:
    """Return the disease phrases named in the question, in order, without repeats.

    Example: "How are epileptic seizures classified?" -> ("epileptic seizures",).
    Returns an empty tuple when no corpus disease is named.
    """
    if not isinstance(question, str):
        raise ValueError("question must be a string.")
    topics: list[str] = []
    seen: set[str] = set()
    for match in _DISEASE_REGEX.finditer(question):
        phrase = match.group(0)
        key = phrase.casefold()
        if key not in seen:
            seen.add(key)
            topics.append(phrase)
    return tuple(topics)


def topic_phrase(question: str) -> str | None:
    """Join the topics into one phrase ("hepatitis D and hepatitis B"), or None."""
    topics = find_topics(question)
    if not topics:
        return None
    if len(topics) == 1:
        return topics[0]
    return ", ".join(topics[:-1]) + " and " + topics[-1]
