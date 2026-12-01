"""Download Marathi Wikipedia and Sangraha (verified/mar) parquet files into data/raw."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))

from huggingface_hub import HfApi, hf_hub_download  # after HF_HOME is set

RAW = ROOT / "data" / "raw"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sangraha-files",
        type=int,
        default=1,
        help="how many verified/mar parquet files",
    )
    args = ap.parse_args()
    api = HfApi()

    wiki = [
        f
        for f in api.list_repo_files("wikimedia/wikipedia", repo_type="dataset")
        if f.startswith("20231101.mr/")
    ]
    sang = sorted(
        f
        for f in api.list_repo_files("ai4bharat/sangraha", repo_type="dataset")
        if f.startswith("verified/mar/") and f.endswith(".parquet")
    )
    print(f"wikipedia files: {wiki}\nsangraha verified/mar files: {len(sang)}")
    jobs = [("wikimedia/wikipedia", f) for f in wiki]
    jobs += [("ai4bharat/sangraha", f) for f in sang[: args.sangraha_files]]
    for repo, f in jobs:
        p = hf_hub_download(
            repo, f, repo_type="dataset", local_dir=RAW / repo.split("/")[1]
        )
        print(p, os.path.getsize(p) // 2**20, "MB")


if __name__ == "__main__":
    main()
