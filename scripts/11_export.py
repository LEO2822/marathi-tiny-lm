"""Write weights-only copies of the trained models for sharing, in the same folder layout as this repo.

data/hf_export/
  README.md                                  (from MODEL_CARD.md)
  runs/<tok>/{config.json, ckpt.safetensors}  model weights only, no optimizer state
  data/tokenizers/<tok>/{tokenizer.json, meta.json}

Downloading that folder into a clone of this repo makes scripts/07_sample.py work unchanged.

  uv run scripts/11_export.py
"""

import argparse
import shutil
from pathlib import Path

import mlx.core as mx

from marathi_tiny_lm.model import load_trained

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", nargs="+", default=["bpe", "akshara", "akshara_v2"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "hf_export")
    args = ap.parse_args()

    for name in args.tok:
        src, dst = ROOT / "runs" / name, args.out / "runs" / name
        dst.mkdir(parents=True, exist_ok=True)
        arrays, meta = mx.load(str(src / "ckpt.safetensors"), return_metadata=True)
        assert isinstance(arrays, dict) and isinstance(meta, dict)
        weights = {k: v for k, v in arrays.items() if k.startswith("model.")}
        mx.save_safetensors(str(dst / "ckpt.safetensors"), weights, metadata=meta)
        shutil.copy(src / "config.json", dst / "config.json")
        tok_src = ROOT / "data" / "tokenizers" / name
        tok_dst = args.out / "data" / "tokenizers" / name
        shutil.copytree(tok_src, tok_dst, dirs_exist_ok=True)

        # self-check: the exported weights load strictly and match the training step
        _, _, step = load_trained(dst)
        assert step == int(meta["step"]), step
        mb = (dst / "ckpt.safetensors").stat().st_size / 1e6
        print(f"{name}: step {step}, {len(weights)} tensors, {mb:.0f} MB -> {dst}")
    shutil.copy(ROOT / "MODEL_CARD.md", args.out / "README.md")


if __name__ == "__main__":
    main()
