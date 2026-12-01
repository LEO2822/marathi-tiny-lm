"""Clean raw parquet text into data/clean/{train,val,test}.txt (NFC, docs separated by a blank line).

Rules: NFC; literal "\\n" -> newline; drop HTML tags and wiki table/template lines; drop lines that repeat
>= --max-line-repeats times inside one source file (site boilerplate); collapse spaces and blank lines;
keep docs with >= --min-chars chars and >= --min-dev share of Devanagari letters; exact dedup across all
sources; split by a hash of the text so the split is deterministic and duplicates cannot cross splits.
"""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pyarrow.parquet as pq
import regex

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "clean"

TAG = regex.compile(r"<[a-zA-Z/!][^>\n]{0,300}>")
BR = regex.compile(r"<br\s*/?>", regex.I)
WIKI_LINE = regex.compile(r"^\s*(\{\||\|\}|\|-|\||!|\{\{|\}\}|__[A-Z]+__)")
CTRL = regex.compile(
    r"[\p{Cc}--[\n]]", regex.V1
)  # control chars except newline (tabs become spaces)
SPACES = regex.compile(r"[ \t  - 　]+")
LETTER = regex.compile(r"\p{L}")
DEV = regex.compile(r"\p{Devanagari}")


def clean_doc(text: str, boiler: set[str]) -> str:
    text = unicodedata.normalize("NFC", text.replace("\\n", "\n").replace("\r", "\n"))
    text = TAG.sub("", BR.sub("\n", text))
    text = CTRL.sub(" ", text.replace("\t", " "))
    lines = []
    for line in text.split("\n"):
        line = SPACES.sub(" ", line).strip()
        if line and not WIKI_LINE.match(line) and line not in boiler:
            lines.append(line)
    return "\n".join(lines)


def dev_share(text: str) -> float:
    letters = len(LETTER.findall(text))
    return len(DEV.findall(text)) / letters if letters else 0.0


def process(
    path: Path, min_chars: int, min_dev: float, max_repeats: int
) -> tuple[list[str], dict]:
    docs = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    counts = Counter(
        line.strip()
        for d in docs
        for line in d.replace("\\n", "\n").split("\n")
        if line.strip()
    )
    boiler = {
        SPACES.sub(" ", unicodedata.normalize("NFC", ln))
        for ln, c in counts.items()
        if c >= max_repeats
    }
    kept, stats = [], Counter(raw=len(docs))
    for d in docs:
        c = clean_doc(d, boiler)
        if len(c) < min_chars:
            stats["short"] += 1
        elif dev_share(c) < min_dev:
            stats["non_marathi"] += 1
        else:
            kept.append(c)
    stats["kept"] = len(kept)
    return kept, dict(stats)


def split_of(text_hash: bytes, val_frac: float, test_frac: float) -> str:
    u = int.from_bytes(text_hash[:8], "big") / 2**64
    return "test" if u < test_frac else "val" if u < test_frac + val_frac else "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--min-dev", type=float, default=0.7)
    ap.add_argument("--max-line-repeats", type=int, default=30)
    ap.add_argument("--val-frac", type=float, default=0.001)
    ap.add_argument("--test-frac", type=float, default=0.0025)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    files = sorted(RAW.rglob("*.parquet"))
    assert files, f"no parquet files under {RAW}"
    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[bytes] = set()
    report = {"files": {}, "splits": Counter(), "chars": Counter(), "dups": 0}
    with ExitStack() as stack, ProcessPoolExecutor(args.workers) as ex:
        outs = {
            s: stack.enter_context(open(OUT / f"{s}.txt", "w", encoding="utf-8"))
            for s in ("train", "val", "test")
        }
        first = dict.fromkeys(outs, True)
        futs = [
            ex.submit(process, f, args.min_chars, args.min_dev, args.max_line_repeats)
            for f in files
        ]
        for f, fut in zip(files, futs, strict=True):
            kept, stats = fut.result()
            for doc in kept:
                h = hashlib.blake2b(doc.encode(), digest_size=16).digest()
                if h in seen:
                    report["dups"] += 1
                    continue
                seen.add(h)
                s = split_of(h, args.val_frac, args.test_frac)
                outs[s].write(doc if first[s] else "\n\n" + doc)
                first[s] = False
                report["splits"][s] += 1
                report["chars"][s] += len(doc)
            report["files"][str(f.relative_to(RAW))] = stats
            print(f.relative_to(RAW), stats, flush=True)
    print(
        f"dups dropped: {report['dups']}\ndocs: {dict(report['splits'])}\nchars: {dict(report['chars'])}"
    )
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
