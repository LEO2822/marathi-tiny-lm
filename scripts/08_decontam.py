"""Find test documents whose text also occurs inside training documents; write data/clean/test_clean.txt.

Whole-document hashing in 02_clean.py misses a test article that sits inside a longer training
article. Here every test doc gives up to --probes evenly spaced substrings of --probe-chars
codepoints; ripgrep searches all of them in train.txt at once. A doc with any probe found in
train is dropped. This is strict: shared boilerplate sentences also count as overlap.

  uv run scripts/08_decontam.py
"""

import argparse
import json
import subprocess
from pathlib import Path

from marathi_tiny_lm.tok import iter_documents

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"


def probes(doc: str, n: int, size: int) -> list[str]:
    """n evenly spaced windows; windows crossing a newline are skipped (rg matches per line)."""
    starts = {(len(doc) - size) * i // max(n - 1, 1) for i in range(n)}
    return [
        w
        for i in sorted(starts)
        if "\n" not in (w := doc[i : i + size]) and len(w) == size
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--probe-chars", type=int, default=64)
    args = ap.parse_args()

    docs = list(iter_documents(CLEAN / "test.txt"))
    doc_probes = [probes(d, args.probes, args.probe_chars) for d in docs]
    patterns = sorted({p for ps in doc_probes for p in ps})
    pattern_file = CLEAN / "test_probes.txt"
    pattern_file.write_text("\n".join(patterns) + "\n")
    found = subprocess.run(
        [
            "rg",
            "--fixed-strings",
            "--only-matching",
            "--no-filename",
            "--no-line-number",
        ]
        + ["--file", str(pattern_file), str(CLEAN / "train.txt")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert found.returncode in (0, 1), found.stderr  # 1 means no match
    hits = set(found.stdout.splitlines())
    leaked = [i for i, ps in enumerate(doc_probes) if hits.intersection(ps)]
    no_probe = sum(not ps for ps in doc_probes)
    keep = [d for i, d in enumerate(docs) if i not in set(leaked)]
    (CLEAN / "test_clean.txt").write_text("\n\n".join(keep))
    report = {
        "test_docs": len(docs),
        "docs_without_probe": no_probe,
        "leaked_docs": len(leaked),
        "leaked_chars": sum(len(docs[i]) for i in leaked),
        "clean_docs": len(keep),
        "clean_chars": sum(map(len, keep)),
        "probes_per_doc": args.probes,
        "probe_chars": args.probe_chars,
    }
    (CLEAN / "decontam.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
