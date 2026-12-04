"""Rule-based detection of the medical aspects a question asks about.

This is deliberately simple and explainable: each aspect has regular
expressions for recognising it in a question and cue expressions for
recognising it in a passage. It does not understand language. It will miss
unusual phrasings and can over-detect when an aspect word is used in passing
(for example "What causes the symptoms of malaria?" detects both Causes and
Symptoms). When no aspect is recognised the question is treated as a general
question rather than guessing aspects.

Passage cues are only a necessary condition for support. The validator also
requires the MedCPT relevance score for an aspect-focused query to reach the
configured threshold, so a keyword alone never counts as support.
"""

import re


# name -> (label, question patterns, passage cue patterns)
_ASPECT_RULES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "symptoms": (
        "Symptoms",
        (
            r"\bsymptoms?\b",
            r"\bsigns?\b",
            r"\bmanifestations?\b",
            r"\bclinical (?:features?|presentation)\b",
            r"\bpresentation\b",
        ),
        (
            r"\bsymptom(?:s|atic)?\b",
            r"\bsigns?\b",
            r"\bmanifest(?:s|ed|ation|ations)?\b",
            r"\bpresent(?:s|ed|ing)? with\b",
            r"\bclinical (?:features?|presentation)\b",
            r"\bcomplain(?:s|ed|t|ts)? of\b",
        ),
    ),
    "causes": (
        "Causes",
        (
            r"\bcause[sd]?\b",
            r"\bcausing\b",
            r"\ba?etiolog(?:y|ies|ical)\b",
            r"\bwhat leads to\b",
        ),
        (
            r"\bcause[sd]?\b",
            r"\bcausing\b",
            r"\bcausative\b",
            r"\ba?etiolog(?:y|ies|ical)\b",
            r"\bdue to\b",
            r"\bresult(?:s|ing)? from\b",
            r"\battributable to\b",
        ),
    ),
    "risk_factors": (
        "Risk factors",
        (
            r"\brisk factors?\b",
            r"\bwho is (?:most )?at risk\b",
            r"\bat (?:high|higher|increased) risk\b",
        ),
        (
            r"\brisk factors?\b",
            r"\bat (?:high |higher |increased )?risk\b",
            r"\b(?:increased|higher|elevated) risk\b",
            r"\bpredispos(?:e|es|ed|ing|ition)\b",
        ),
    ),
    "transmission": (
        "Transmission",
        (
            r"\btransmi(?:t|ts|tted|tting|ssion|ssible)\b",
            r"\bspread(?:s|ing)?\b",
            r"\bcontagious\b",
        ),
        (
            r"\btransmi(?:t|ts|tted|tting|ssion|ssible)\b",
            r"\bspread(?:s|ing)?\b",
            r"\bcontagio(?:us|n)\b",
            r"\bperson[- ]to[- ]person\b",
            r"\bvectors?\b",
        ),
    ),
    "diagnosis": (
        "Diagnosis",
        (
            r"\bdiagnos(?:e|ed|es|is|ing|tic)\b",
            r"\btest(?:s|ed|ing)?\b",
            r"\bscreen(?:s|ed|ing)?\b",
            r"\bdetect(?:ed|ing|ion)?\b",
        ),
        (
            r"\bdiagnos(?:e|ed|es|is|ing|tic)\b",
            r"\btest(?:s|ed|ing)?\b",
            r"\bscreen(?:s|ed|ing)?\b",
            r"\bdetect(?:s|ed|ing|ion)?\b",
            r"\blaborator(?:y|ies)\b",
            r"\bconfirm(?:s|ed|ation)?\b",
        ),
    ),
    "treatment": (
        "Treatment",
        (
            r"\btreat(?:s|ed|ing|ment|ments)?\b",
            r"\btherap(?:y|ies|eutic)\b",
            r"\bmanag(?:e|ed|ing|ement)\b",
            r"\bmedications?\b",
            r"\bmedicines?\b",
            r"\bcure[sd]?\b",
        ),
        (
            r"\btreat(?:s|ed|ing|ment|ments)?\b",
            r"\btherap(?:y|ies|eutic)\b",
            r"\bmanag(?:e|ed|ing|ement)\b",
            r"\bmedications?\b",
            r"\bmedicines?\b",
            r"\bdrugs?\b",
            r"\badminist(?:er|ered|ering|ration)\b",
            r"\bregimens?\b",
            r"\bprescri(?:be|bed|bing|ption)\b",
        ),
    ),
    "dosage": (
        "Dosage",
        (
            r"\bdos(?:e|es|age|ages|ing)\b",
            r"\bhow (?:much|many mg)\b",
        ),
        (
            r"\bdos(?:e|es|age|ages|ing)\b",
            r"\b\d+(?:[.,]\d+)?\s?(?:mg|g|mcg|µg|ml|mL|iu|IU|units?)\b",
            r"\bper (?:day|dose|kg)\b",
            r"\bevery \d+(?:\s?[-–]\s?\d+)? hours\b",
        ),
    ),
    "prevention": (
        "Prevention",
        (
            r"\bprevent(?:s|ed|ing|ion|ive)?\b",
            r"\bavoid(?:s|ed|ing)?\b",
            r"\bvaccin(?:e|es|ation|ated)\b",
            r"\bprophyla(?:xis|ctic)\b",
            r"\bprotect(?:s|ed|ing|ion)?\b",
        ),
        (
            r"\bprevent(?:s|ed|ing|ion|ive)?\b",
            r"\bavoid(?:s|ed|ing|ance)?\b",
            r"\bvaccin(?:e|es|ation|ated)\b",
            r"\bimmuni[sz](?:e|ed|ation)\b",
            r"\bprophyla(?:xis|ctic)\b",
            r"\bprotect(?:s|ed|ing|ion|ive)?\b",
            r"\breduc(?:e|es|ed|ing) the risk\b",
        ),
    ),
    "complications": (
        "Complications",
        (
            r"\bcomplications?\b",
            r"\blong[- ]term effects?\b",
            r"\bconsequences?\b",
        ),
        (
            r"\bcomplications?\b",
            r"\blong[- ]term\b",
            r"\blead(?:s)? to\b",
            r"\bresult(?:s)? in\b",
            r"\bdamage\b",
        ),
    ),
    "prognosis": (
        "Prognosis",
        (
            r"\bprognos(?:is|tic)\b",
            r"\boutcomes?\b",
            r"\bsurvival\b",
            r"\blife expectancy\b",
            r"\bmortality\b",
        ),
        (
            r"\bprognos(?:is|tic)\b",
            r"\boutcomes?\b",
            r"\bsurviv(?:al|e|ed)\b",
            r"\blife expectancy\b",
            r"\bmortality\b",
            r"\bfatal(?:ity)?\b",
            r"\brecover(?:y|ed|s)?\b",
        ),
    ),
}

_QUESTION_PATTERNS = {
    name: [re.compile(pattern, re.IGNORECASE) for pattern in rule[1]]
    for name, rule in _ASPECT_RULES.items()
}
_PASSAGE_PATTERNS = {
    name: [re.compile(pattern, re.IGNORECASE) for pattern in rule[2]]
    for name, rule in _ASPECT_RULES.items()
}

ASPECT_LABELS = {name: rule[0] for name, rule in _ASPECT_RULES.items()}

# Words removed when building an aspect-focused query from a question.
_QUERY_STOPWORDS = frozenset(
    """
    a an the and or of for in on to with about what which how who why when
    where is are was were be been do does did can could should would will
    may might its it their there this that these those main common most
    usual usually typical typically recommended best known any some all
    please tell me explain describe list give
    """.split()
)


def detect_aspects(question: str) -> tuple[str, ...]:
    """Return the aspect names a question asks about, in order of appearance.

    Returns an empty tuple when no aspect is recognised; callers treat that
    as a general question instead of inventing aspects.
    """
    if not isinstance(question, str):
        raise ValueError("question must be a string.")
    found = []
    for name, patterns in _QUESTION_PATTERNS.items():
        positions = [
            match.start()
            for pattern in patterns
            for match in [pattern.search(question)]
            if match is not None
        ]
        if positions:
            found.append((min(positions), name))
    return tuple(name for _, name in sorted(found))


def passage_mentions_aspect(passage_text: str, aspect: str) -> bool:
    """Return True if the passage contains a cue word for the aspect.

    This is a necessary, not sufficient, condition for support.
    """
    return any(pattern.search(passage_text) for pattern in _PASSAGE_PATTERNS[aspect])


def aspect_query(question: str, aspect: str) -> str:
    """Build a short aspect-focused query, for example "Symptoms of diabetes".

    The topic is what remains of the question after removing aspect words and
    common question words. If nothing remains, the full question is used.
    """
    remainder = question
    for patterns in _QUESTION_PATTERNS.values():
        for pattern in patterns:
            remainder = pattern.sub(" ", remainder)
    words = [
        word
        for word in re.findall(r"[\w'-]+", remainder)
        if word.casefold() not in _QUERY_STOPWORDS
    ]
    topic = " ".join(words) if words else question.strip()
    return f"{ASPECT_LABELS[aspect]} of {topic}"
