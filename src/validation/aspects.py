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

Aspect-focused queries use a fixed template per aspect and the disease named
in the question ("Treatment of low back pain"); see ``aspect_query``. They
are never built by deleting words from the question: in multi-part questions
that left fragments of the other parts in the query, which MedCPT scored far
too low (Phase 2 analysis, docs/SAFETY_AND_THRESHOLD_ANALYSIS.md).
"""

import re

from src.validation.topics import topic_phrase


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
            # "measure" is deliberately not a diagnosis word: it matched
            # "What does HbA1c measure" (Q04, a monitoring question) and
            # "preventive measures", and caused the false refusal on Q04.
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
            r"\binterventions?\b",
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
            r"\binterventions?\b",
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
    "rehabilitation": (
        "Rehabilitation",
        (
            r"\brehabilitat(?:e|ed|ing|ion|ive)\b",
            r"\bphysiotherap(?:y|ist|ists)\b",
            r"\bphysical therap(?:y|ies|ist)\b",
        ),
        (
            r"\brehabilitat(?:e|ed|ing|ion|ive)\b",
            r"\bphysiotherap(?:y|ist|ists)\b",
            r"\bphysical therap(?:y|ies|ist)\b",
            r"\bassistive (?:products?|technolog(?:y|ies)|devices?)\b",
            r"\bexercise therapy\b",
        ),
    ),
    "monitoring": (
        "Monitoring",
        (
            r"\bmonitor(?:s|ed|ing)?\b",
            r"\bfollow[- ]up\b",
        ),
        (
            r"\bmonitor(?:s|ed|ing)?\b",
            r"\bfollow[- ]up\b",
            r"\bcheck[- ]?ups?\b",
            r"\bmeasur(?:e|es|ed|ing|ements?)\b",
            r"\bhba1c\b",
            r"\bglycated ha?emoglobin\b",
            r"\btargets?\b",
        ),
    ),
    "classification": (
        "Classification",
        (
            r"\bclassif(?:y|ied|ies|ication|ications)\b",
            r"\b(?:types?|kinds?|forms?|subtypes?) of\b",
            r"\bcategor(?:y|ies|ised|ized)\b",
            r"\bdifference between\b",
            r"\bdistinguish(?:es|ed|ing)?\b",
        ),
        (
            r"\bclassif(?:y|ied|ies|ication|ications)\b",
            r"\b(?:types?|subtypes?|forms?|categor(?:y|ies))\b",
            r"\bdivided into\b",
            r"\bcharacteri[sz](?:ed|es) by\b",
            r"\bdefined (?:as|by)\b",
        ),
    ),
    "daily_life": (
        "Impact on daily life",
        (
            r"\bdaily (?:life|living|activities|functioning)\b",
            r"\bquality of life\b",
            r"\beveryday life\b",
            r"\baffect(?:s|ed)? (?:a person's |people's |their )?(?:life|lives|work|school)\b",
        ),
        (
            r"\bdaily (?:life|living|activities|functioning)\b",
            r"\bquality of life\b",
            r"\bstigma\b",
            r"\bdiscrimination\b",
            r"\bdisabilit(?:y|ies)\b",
            r"\b(?:school|work|employment)\b",
            r"\bsocial\b",
        ),
    ),
    "lifestyle": (
        "Lifestyle and physical activity",
        (
            r"\bphysical activit(?:y|ies)\b",
            r"\bexercis(?:e|es|ing)\b",
            r"\blifestyle\b",
            r"\bdiet(?:s|ary)?\b",
            r"\bnutrition\b",
        ),
        (
            r"\bphysical(?:ly)? activ(?:e|ity|ities)\b",
            r"\bexercis(?:e|es|ing)\b",
            r"\blifestyle\b",
            r"\bdiet(?:s|ary)?\b",
            r"\bnutrition\b",
            r"\bbody weight\b",
        ),
    ),
}

# Phrases matched first. Their text is masked before the single-word patterns
# run, so the words inside them do not trigger other aspects. Example:
# "improve symptoms and quality of life" asks about treatment, not about
# symptoms or daily life.
_PHRASE_RULES: tuple[tuple[str, str], ...] = (
    (
        r"\b(?:improv|reliev|reduc|control|alleviat|eas|manag)\w*\s+"
        r"(?:the |their |its )?(?:symptoms?|quality of life)"
        r"(?:\s+(?:and|or)\s+(?:symptoms?|quality of life))?",
        "treatment",
    ),
)

# Query template per aspect; "{topic}" is the disease named in the question.
_QUERY_TEMPLATES: dict[str, str] = {
    "symptoms": "Symptoms and signs of {topic}",
    "causes": "Causes of {topic}",
    "risk_factors": "Risk factors for {topic}",
    "transmission": "Transmission of {topic}",
    "diagnosis": "Diagnosis and tests for {topic}",
    "treatment": "Treatment of {topic}",
    "dosage": "Dosage of medicines for {topic}",
    "prevention": "Prevention of {topic}",
    "complications": "Complications of {topic}",
    "prognosis": "Prognosis and outcomes of {topic}",
    "rehabilitation": "Rehabilitation for {topic}",
    "monitoring": "Monitoring of {topic}",
    "classification": "Classification and types of {topic}",
    "daily_life": "Impact of {topic} on daily life",
    "lifestyle": "Physical activity and lifestyle in {topic}",
}

# Phrasing-specific templates, checked before _QUERY_TEMPLATES. A question
# that asks for the "forms" or "types" of a disease gets a query using those
# words: "Classification and types of multiple sclerosis" scored -7.1 against
# the WHO passage listing the clinical forms of MS (RRMS, SPMS, PPMS), while
# "Clinical forms and types of multiple sclerosis" scores 3.7 (Task 2.6).
# Questions phrased with "classified", "distinguish" or "difference between"
# keep the general template: for them the new wording also accepted epilepsy
# passages that do not describe seizure types.
_PHRASED_TEMPLATES: dict[str, tuple[tuple[re.Pattern[str], str], ...]] = {
    "classification": (
        (
            re.compile(r"\b(?:clinical )?(?:forms?|types?|kinds?|subtypes?) of\b", re.IGNORECASE),
            "Clinical forms and types of {topic}",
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

_PHRASE_PATTERNS = [(re.compile(pattern, re.IGNORECASE), name) for pattern, name in _PHRASE_RULES]

ASPECT_LABELS = {name: rule[0] for name, rule in _ASPECT_RULES.items()}

def detect_aspects(question: str) -> tuple[str, ...]:
    """Return the aspect names a question asks about, in order of appearance.

    Returns an empty tuple when no aspect is recognised; callers treat that
    as a general question instead of inventing aspects.
    """
    if not isinstance(question, str):
        raise ValueError("question must be a string.")
    first_position: dict[str, int] = {}
    # Phrase rules first; mask their text so it cannot match other aspects.
    masked = question
    for pattern, name in _PHRASE_PATTERNS:
        for match in pattern.finditer(question):
            first_position[name] = min(first_position.get(name, match.start()), match.start())
            masked = masked[: match.start()] + " " * (match.end() - match.start()) + masked[match.end() :]
    for name, patterns in _QUESTION_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(masked)
            if match is not None:
                first_position[name] = min(first_position.get(name, match.start()), match.start())
    return tuple(name for name, _ in sorted(first_position.items(), key=lambda item: item[1]))


def passage_mentions_aspect(passage_text: str, aspect: str) -> bool:
    """Return True if the passage contains a cue word for the aspect.

    This is a necessary, not sufficient, condition for support.
    """
    return any(pattern.search(passage_text) for pattern in _PASSAGE_PATTERNS[aspect])


def aspect_query(question: str, aspect: str) -> str:
    """Build the aspect-focused query MedCPT scores for one aspect.

    With a corpus disease named in the question the query is a fixed template,
    for example "Treatment of low back pain" or "Transmission of hepatitis C".
    The disease phrase is taken from the question, never from the passage
    being judged. Without a recognised disease the full question is kept:
    "Treatment: How is malaria treated?".
    """
    topic = topic_phrase(question)
    if topic is None:
        return f"{ASPECT_LABELS[aspect]}: {question.strip()}"
    for pattern, template in _PHRASED_TEMPLATES.get(aspect, ()):
        if pattern.search(question):
            return template.format(topic=topic)
    return _QUERY_TEMPLATES[aspect].format(topic=topic)
