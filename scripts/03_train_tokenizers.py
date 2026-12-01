"""Train both BPE tokenizers from the same deterministic train sample."""

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from marathi_tiny_lm.akshara import aksharas
from marathi_tiny_lm.tok import (
    BYTE_TOKENS,
    DATA_DIR,
    EOS,
    INVENTORY_CAP,
    NAMES,
    PLACEHOLDER_ESCAPE,
    SPLIT_PATTERN,
    check_placeholder_collisions,
    iter_documents,
    train_tokenizer,
)

VOCAB_SIZE = 16_384


def sample_documents(path: Path, max_chars: int) -> Iterator[str]:
    total = 0
    for doc in iter_documents(path):
        check_placeholder_collisions(doc)
        total += len(doc)

    if total <= max_chars:
        yield from iter_documents(path)
        return

    # Center equal-sized sample windows throughout the train split.
    windows = min(32, max_chars)
    gaps = total - max_chars
    ranges = []
    for index in range(windows):
        margin = (2 * index + 1) * gaps // (2 * windows)
        ranges.append(
            (
                index * max_chars // windows + margin,
                (index + 1) * max_chars // windows + margin,
            )
        )
    remaining = iter(ranges)
    start, stop = next(remaining)
    offset = 0
    for doc in iter_documents(path):
        end = offset + len(doc)
        while start < end:
            yield doc[max(start - offset, 0) : stop - offset]
            if stop > end:
                break
            if (window := next(remaining, None)) is None:
                return
            start, stop = window
        offset = end


def build_inventory(documents: list[str]) -> tuple[dict[str, str], dict]:
    counts = Counter()
    total = 0
    for doc in documents:
        clusters = aksharas(doc)
        total += len(clusters)
        counts.update(cluster for cluster in clusters if len(cluster) > 1)

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[
        :INVENTORY_CAP
    ]
    inventory = {
        cluster: chr(PLACEHOLDER_ESCAPE + index)
        for index, (cluster, _) in enumerate(ranked, start=1)
    }
    covered = sum(count for _, count in ranked)
    multi = counts.total()
    return inventory, {
        "inventory_size": len(inventory),
        "inventory_cap": INVENTORY_CAP,
        "inventory_min_frequency": ranked[-1][1] if ranked else None,
        "inventory_tiebreak": "Unicode codepoint order",
        "inventory_coverage": covered / multi if multi else 0.0,
        "akshara_coverage": (total - multi + covered) / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-chars", type=int, default=300_000_000)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if args.sample_chars < 1:
        parser.error("--sample-chars must be positive")

    documents = list(
        sample_documents(args.data_dir / "clean" / "train.txt", args.sample_chars)
    )
    if not documents:
        parser.error("The train split is empty")
    sample_chars = sum(map(len, documents))
    print(
        f"Train sample: {sample_chars:,} characters in {len(documents):,} documents or fragments",
        flush=True,
    )
    inventory, coverage = build_inventory(documents)
    results = []
    for name in NAMES:
        mapping = inventory if name == "akshara" else {}
        tokenizer = train_tokenizer(documents, mapping, VOCAB_SIZE)
        vocab_size = tokenizer.get_vocab_size()
        if vocab_size != VOCAB_SIZE:
            raise ValueError(
                f"{name} produced {vocab_size:,} tokens, expected {VOCAB_SIZE:,}"
            )
        meta = {
            "name": name,
            "vocab_size": vocab_size,
            "eos_id": tokenizer.token_to_id(EOS),
            "sample_chars": sample_chars,
            "inventory": mapping,
            "inventory_size": len(mapping),
            "settings": {
                "model": "BPE",
                "normalizer": "NFC before grapheme mapping and tokenization",
                "pre_tokenizer": {
                    "type": "Split",
                    "pattern": SPLIT_PATTERN,
                    "behavior": "isolated",
                },
                "special_tokens": [EOS],
                "byte_fallback_tokens": len(BYTE_TOKENS),
                "min_frequency": 1,
                "sample_method": "centered character windows across the train split",
            },
        }
        if name == "akshara":
            meta.update(coverage)
        results.append((name, tokenizer, meta))
        print(
            f"{name}: {vocab_size:,} tokens, {len(mapping):,} inventory entries",
            flush=True,
        )

    for name, tokenizer, meta in results:
        output = args.data_dir / "tokenizers" / name
        output.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(output / "tokenizer.json"))
        (output / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
