"""Unicode grapheme segmentation and rule-based Marathi text metrics."""

from unicodedata import normalize

import regex

GRAPHEMES = regex.compile(r"\X")
_CONSONANT = r"[\p{Devanagari}&&\p{Indic_Syllabic_Category=Consonant}]"
_VOWEL = r"[\p{Devanagari}&&\p{Indic_Syllabic_Category=Vowel_Independent}]"
_MATRA = r"[\p{Devanagari}&&\p{Indic_Syllabic_Category=Vowel_Dependent}]"
_MARK = rf"(?:{_MATRA}|[\u0900-\u0903\u093c\u094d])"
_MALFORMED = regex.compile(
    rf"^(?!{_CONSONANT}|{_VOWEL}).*{_MARK}"
    rf"|(?<!{_CONSONANT})\u093c"
    rf"|(?<!{_CONSONANT}\u093c?)\u094d"
    rf"|\u094d[\u200c\u200d]*{_MATRA}"
    rf"|{_MATRA}{{2}}",
    regex.V1,
)


def aksharas(text: str) -> list[str]:
    """Return the extended grapheme clusters of NFC text."""
    return GRAPHEMES.findall(normalize("NFC", text))


def broken_akshara_rate(text: str, spans: list[tuple[int, int]]) -> dict:
    """Count multi-codepoint graphemes with a token boundary inside them.

    Spans and graphemes use the same input coordinates. Byte fallback can give
    several tokens the same span because they encode one codepoint together.
    """
    boundaries = {point for span in spans for point in span}
    total = broken = 0
    for cluster in GRAPHEMES.finditer(text):
        start, end = cluster.span()
        if end - start > 1:
            total += 1
            broken += any(point in boundaries for point in range(start + 1, end))
    return {"broken": broken, "total": total, "rate": broken / total if total else 0.0}


def malformed_akshara_rate(text: str) -> dict:
    """Count clusters that violate the Devanagari mark rules below.

    Matras, virama, nukta and nasal or breath marks need a Devanagari base.
    Nukta must follow a consonant. Virama must follow a consonant or its nukta.
    A matra cannot follow virama (with or without joiners) or another matra.
    The denominator includes every grapheme, including non-Devanagari text.
    """
    clusters = aksharas(text)
    total = len(clusters)
    malformed = sum(bool(_MALFORMED.search(cluster)) for cluster in clusters)
    return {
        "malformed": malformed,
        "total": total,
        "rate": malformed / total if total else 0.0,
    }
