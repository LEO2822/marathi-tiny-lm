"""Per-word attribution of token bits and a bootstrap over documents or prompts.

A word is a maximal run of non-whitespace characters. Word boundaries come from the text alone,
so they are the same for every tokenizer and per-word bits pair up across tokenizers.
"""

import re

import numpy as np
import regex

from .akshara import _CONSONANT, GRAPHEMES

# str.split() whitespace, so train counts and test words agree
WORD = re.compile(r"\S+")
VIRAMA = chr(0x094D)
CONJUNCT = regex.compile(VIRAMA + _CONSONANT, regex.V1)


def word_owner(text: str) -> tuple[list[re.Match], np.ndarray]:
    """Words of `text` and, per character, the index of its word (-1 for whitespace)."""
    words = list(WORD.finditer(text))
    owner = np.full(len(text), -1)
    for i, m in enumerate(words):
        owner[m.start() : m.end()] = i
    return words, owner


def token_words(text: str, spans: list[tuple[int, int]]) -> np.ndarray:
    """Index (in WORD.finditer order) of the word holding each token's last character, or -1 when
    that character is whitespace. A leading space thus goes with the following word, and
    whitespace-only tokens get -1."""
    return word_owner(text)[1][np.array([end - 1 for _, end in spans], dtype=int)]


def word_bits(
    n_words: int, owner: np.ndarray, bits: np.ndarray
) -> tuple[np.ndarray, float]:
    """Sum token bits per word; return (bits per word, bits of tokens owned by no word)."""
    inside = owner >= 0
    per_word = np.bincount(owner[inside], weights=bits[inside], minlength=n_words)
    return per_word, float(bits[~inside].sum())


def doc_words(text: str, bpe_spans: list[tuple[int, int]], inventory) -> dict:
    """Words of one document, the per-character word index and the word bucket flags.

    conjunct: contains a virama followed by a consonant.
    bpe_cut:  a `bpe` token boundary falls inside one of its multi-codepoint aksharas.
    rare:     contains a multi-codepoint akshara outside the `akshara` inventory.
    """
    words, owner = word_owner(text)
    cut, rare = np.zeros(len(words), bool), np.zeros(len(words), bool)
    boundaries = {p for span in bpe_spans for p in span}
    for c in GRAPHEMES.finditer(text):
        start, end = c.span()
        if end - start > 1 and owner[start] >= 0:
            cut[owner[start]] |= any(p in boundaries for p in range(start + 1, end))
            rare[owner[start]] |= c[0] not in inventory
    return {
        "owner": owner,
        "words": [m[0] for m in words],
        "conjunct": np.array([bool(CONJUNCT.search(m[0])) for m in words], bool),
        "bpe_cut": cut,
        "rare": rare,
    }


def boot_weights(units: int, n: int = 1000, seed: int = 0) -> np.ndarray:
    """[n, units] resample counts: unit i appears w[r, i] times in resample r. Reuse one matrix for
    every arm and bucket so the comparison stays paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(units, np.full(units, 1 / units), size=n).astype(float)


def ci95(samples: np.ndarray) -> list[float]:
    return np.nanpercentile(samples, [2.5, 97.5], axis=0).tolist()
