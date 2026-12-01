import numpy as np

from marathi_tiny_lm.analysis import boot_weights, doc_words, token_words, word_bits

TEXT = "ab  क्ष\nx"  # words: ab [0, 2), क्ष [4, 7), x [8, 9)
# tokens: "ab", " ", " क्ष" (leading space), "\n", then "x" as two byte-fallback tokens
SPANS = [(0, 2), (2, 3), (3, 7), (7, 8), (8, 9), (8, 9)]


def test_token_goes_to_word_of_its_last_char():
    assert token_words(TEXT, SPANS).tolist() == [0, -1, 1, -1, 2, 2]
    assert token_words("", []).tolist() == []


def test_word_bits_add_up_to_total():
    bits = np.arange(1.0, 7.0)
    per_word, other = word_bits(3, token_words(TEXT, SPANS), bits)
    assert per_word.tolist() == [1, 3, 11] and other == 6
    assert per_word.sum() + other == bits.sum()


def test_doc_words_flags():
    cut_inside = [(0, 2), (2, 5), (5, 7), (7, 8), (8, 9)]
    info = doc_words(TEXT, cut_inside, inventory=set())
    assert info["words"] == ["ab", "क्ष", "x"]
    assert info["conjunct"].tolist() == [False, True, False]
    assert info["bpe_cut"].tolist() == [False, True, False]
    assert info["rare"].tolist() == [False, True, False]
    info = doc_words(TEXT, SPANS, inventory={"क्ष"})
    assert not info["bpe_cut"].any() and not info["rare"].any()
    # a virama at the end of a word is not a conjunct
    assert doc_words("क्", [(0, 2)], set())["conjunct"].tolist() == [False]


def test_boot_weights_resample_all_units():
    w = boot_weights(7, n=50, seed=1)
    assert w.shape == (50, 7) and (w.sum(1) == 7).all()
    assert np.array_equal(w, boot_weights(7, n=50, seed=1))
