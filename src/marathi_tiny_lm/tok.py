"""Lossless codepoint and akshara BPE tokenizers."""

import json
import re
from collections.abc import Iterable, Iterator
from itertools import batched
from pathlib import Path
from unicodedata import normalize

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from .akshara import GRAPHEMES

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
NAMES = ("bpe", "akshara")
TOKENIZER_NAMES = (*NAMES, "akshara_v2")
EOS = "<eos>"
BYTE_TOKENS = [f"<0x{byte:02X}>" for byte in range(256)]
INVENTORY_CAP = 3000
PLACEHOLDER_ESCAPE = 0xF0000
_ESCAPE = chr(PLACEHOLDER_ESCAPE)
_RESERVED_RANGE = f"[{_ESCAPE}-{chr(PLACEHOLDER_ESCAPE + INVENTORY_CAP)}]"
_RESERVED = re.compile(_RESERVED_RANGE)
_ESCAPED_OR_PLACEHOLDER = re.compile(rf"{_ESCAPE}({_RESERVED_RANGE})|{_RESERVED_RANGE}")

# GPT-style: a word keeps one leading space. "<" never merges with what follows, so literal text
# cannot form an EOS or byte fallback token.
SPLIT_PATTERN = r" ?[^\s<]+| ?<|\s+(?!\S)|\s+"


def iter_documents(path: Path) -> Iterator[str]:
    """Read the cleaner's blank-line-separated documents in file order."""
    lines = []
    with path.open(encoding="utf-8", newline="") as source:
        for line in source:
            if line == "\n":
                if lines:
                    yield "".join(lines).removesuffix("\n")
                    lines.clear()
            else:
                lines.append(line)
        if lines:
            yield "".join(lines)


def check_placeholder_collisions(text: str) -> None:
    if match := _RESERVED.search(text):
        raise ValueError(f"Corpus contains reserved placeholder U+{ord(match[0]):X}")


def _replace_aksharas(text: str, inventory: dict[str, str]) -> str:
    return "".join(
        inventory.get(cluster, cluster) for cluster in GRAPHEMES.findall(text)
    )


def train_tokenizer(
    documents: Iterable[str], inventory: dict[str, str], vocab_size: int
) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(SPLIT_PATTERN), "isolated")
    tokenizer.decoder = decoders.ByteFallback()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=[EOS, *BYTE_TOKENS],
        show_progress=False,
    )
    texts = (normalize("NFC", doc) for doc in documents)
    if inventory:
        texts = (_replace_aksharas(doc, inventory) for doc in texts)
    tokenizer.train_from_iterator(batched(texts, 256), trainer)
    if any(tokenizer.token_to_id(symbol) is None for symbol in inventory.values()):
        raise ValueError("The trained vocabulary is missing an inventory symbol")
    tokenizer.encode_special_tokens = True
    return tokenizer


class Tok:
    def __init__(self, tokenizer: Tokenizer, inventory: dict[str, str]) -> None:
        self._tokenizer = tokenizer
        self._tokenizer.encode_special_tokens = True
        self._inventory = inventory
        self._reverse = {ord(symbol): cluster for cluster, symbol in inventory.items()}
        self._escape = {
            point: _ESCAPE + chr(point) for point in (*self._reverse, ord(_ESCAPE))
        }
        self.vocab_size = tokenizer.get_vocab_size()
        eos_id = tokenizer.token_to_id(EOS)
        if eos_id is None:
            raise ValueError("Tokenizer has no EOS token")
        self.eos_id = eos_id

    @classmethod
    def load(cls, name: str, *, data_dir: Path = DATA_DIR) -> "Tok":
        if name not in TOKENIZER_NAMES:
            raise ValueError(
                f"Unknown tokenizer {name!r}. Choose from {TOKENIZER_NAMES}."
            )
        directory = data_dir / "tokenizers" / name
        metadata = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        return cls(tokenizer, metadata["inventory"])

    def _prepare(self, text: str) -> str:
        text = normalize("NFC", text)
        if self._inventory:
            if _RESERVED.search(text):
                text = text.translate(self._escape)
            text = _replace_aksharas(text, self._inventory)
        return text

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(self._prepare(text), add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        prepared = [self._prepare(text) for text in texts]
        return [
            encoded.ids
            for encoded in self._tokenizer.encode_batch_fast(
                prepared, add_special_tokens=False
            )
        ]

    def decode(self, ids: list[int]) -> str:
        # ByteFallback needs the reserved byte tokens, so remove just EOS here.
        if self.eos_id in ids:
            ids = [token for token in ids if token != self.eos_id]
        text = self._tokenizer.decode(ids, skip_special_tokens=False)
        if self._inventory and _ESCAPE in text:
            return _ESCAPED_OR_PLACEHOLDER.sub(
                lambda match: match[1] or self._reverse.get(ord(match[0]), match[0]),
                text,
            )
        return text.translate(self._reverse) if self._inventory else text

    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        nfc = normalize("NFC", text)
        if not self._inventory and nfc == text:
            encoded = self._tokenizer.encode(text, add_special_tokens=False)
            return encoded.ids, encoded.offsets

        pieces = []
        original_spans = []
        for match in GRAPHEMES.finditer(text):
            cluster = match[0]
            start, end = match.span()
            normalized = cluster if nfc == text else normalize("NFC", cluster)
            if symbol := self._inventory.get(normalized):
                pieces.append(symbol)
                original_spans.append((start, end))
                continue
            for index, char in enumerate(normalized, start):
                piece = self._escape.get(ord(char), char) if self._inventory else char
                span = (index, index + 1) if normalized == cluster else (start, end)
                pieces.append(piece)
                original_spans.extend([span] * len(piece))

        encoded = self._tokenizer.encode("".join(pieces), add_special_tokens=False)
        spans = [
            (original_spans[start][0], original_spans[end - 1][1])
            for start, end in encoded.offsets
        ]
        return encoded.ids, spans
