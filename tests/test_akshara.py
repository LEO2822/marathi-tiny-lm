import pytest

from marathi_tiny_lm.akshara import (
    aksharas,
    broken_akshara_rate,
    malformed_akshara_rate,
)


def test_aksharas_keep_conjuncts_and_normalize():
    assert aksharas("क्षज्ञश्रर्‍क़e\u0301३") == ["क्ष", "ज्ञ", "श्र", "र्‍क़", "é", "३"]
    assert aksharas("र्‍") == ["र्‍"]


def test_broken_akshara_rate_counts_graphemes_once():
    assert broken_akshara_rate("क्षज्ञx", [(0, 1), (1, 2), (2, 3), (3, 6), (6, 7)]) == {
        "broken": 1,
        "total": 2,
        "rate": 0.5,
    }
    assert broken_akshara_rate("x", [(0, 1)] * 3) == {
        "broken": 0,
        "total": 0,
        "rate": 0.0,
    }


@pytest.mark.parametrize(
    "text", ["ि", "्", "़", "ं", "ँ", "ः", "xि", "क्ि", "क्‍ि", "काि", "अ्", "अ़"]
)
def test_malformed_marks(text):
    assert malformed_akshara_rate(text) == {"malformed": 1, "total": 1, "rate": 1.0}


def test_malformed_rate_counts_all_graphemes():
    assert malformed_akshara_rate("कािक़क्षर्‍त्‌कंप३x") == {
        "malformed": 1,
        "total": 8,
        "rate": 1 / 8,
    }
    assert malformed_akshara_rate("") == {"malformed": 0, "total": 0, "rate": 0.0}
