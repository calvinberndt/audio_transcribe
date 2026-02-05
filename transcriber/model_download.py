from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Voxtral model weights from Hugging Face."
    )
    parser.add_argument(
        "--repo-id",
        default=os.getenv("VOXTRAL_MODEL_ID", "mistralai/Voxtral-Mini-4B-Realtime-2602"),
        help="Hugging Face model repo id.",
    )
    parser.add_argument(
        "--local-dir",
        default=os.getenv("VOXTRAL_LOCAL_PATH", "models/Voxtral-Mini-4B-Realtime-2602"),
        help="Local output folder for model files.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional model revision (branch/tag/commit).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Parallel worker count for downloads.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force a fresh download (ignore local cache).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    token = os.getenv("HF_TOKEN")
    local_dir = Path(args.local_dir).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.repo_id} -> {local_dir}")
    if not token:
        print("HF_TOKEN not set; proceeding anonymously.")

    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(local_dir),
        token=token,
        revision=args.revision,
        max_workers=args.max_workers,
        force_download=args.force,
    )
    print(f"Done. Model available at: {path}")
