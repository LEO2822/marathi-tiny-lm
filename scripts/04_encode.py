"""Stream the clean splits through the Rust batch encoder into flat uint16 files."""

import argparse
import json
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from marathi_tiny_lm.tok import (
    DATA_DIR,
    NAMES,
    TOKENIZER_NAMES,
    Tok,
    check_placeholder_collisions,
    iter_documents,
)

SPLITS = ("train", "val", "test")
BATCH_CHARS = 256_000


def document_batches(path: Path) -> Iterator[tuple[list[str], int]]:
    docs, chars = [], 0
    for doc in iter_documents(path):
        check_placeholder_collisions(doc)
        docs.append(doc)
        chars += len(doc)
        if chars >= BATCH_CHARS:
            yield docs, chars
            docs, chars = [], 0
    if docs:
        yield docs, chars


def encode_split(tok: Tok, source: Path, output: Path) -> dict[str, int]:
    documents = chars = tokens = 0
    with output.open("wb") as dest:
        for docs, batch_chars in document_batches(source):
            tok_ids = tok.encode_batch(docs)
            count = 0
            for ids in tok_ids:
                ids.append(tok.eos_id)
                count += len(ids)
            encoded = np.fromiter(
                chain.from_iterable(tok_ids), dtype=np.uint16, count=count
            )
            encoded.tofile(dest)
            documents += len(docs)
            chars += batch_chars
            tokens += count
    return {"documents": documents, "chars": chars, "tokens": tokens}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--name", choices=TOKENIZER_NAMES)
    args = parser.parse_args()

    for name in (args.name,) if args.name else NAMES:
        tok = Tok.load(name, data_dir=args.data_dir)
        if tok.vocab_size > np.iinfo(np.uint16).max:
            raise ValueError(f"{name} vocabulary exceeds the uint16 limit")
        output = args.data_dir / "tokens" / name
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as temp_dir:
            temp = Path(temp_dir)
            meta = {}
            for split in SPLITS:
                meta[split] = encode_split(
                    tok, args.data_dir / "clean" / f"{split}.txt", temp / f"{split}.bin"
                )
                print(f"{name} {split}: {meta[split]}", flush=True)
            (temp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            for path in temp.iterdir():
                path.replace(output / path.name)


if __name__ == "__main__":
    main()
