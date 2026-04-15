
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import ensure_dir, setup_logging, build_balanced_paper_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the paper-style balanced train/test split at the nodule level.")
    parser.add_argument("--features_csv", required=True, type=str)
    parser.add_argument("--train_out", default="outputs/train_features_paper.csv", type=str)
    parser.add_argument("--test_out", default="outputs/test_features_paper.csv", type=str)
    parser.add_argument("--manifest_out", default="outputs/paper_split_manifest.csv", type=str)
    parser.add_argument("--random_state", default=42, type=int)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    df = pd.read_csv(args.features_csv)
    train_df, test_df, manifest = build_balanced_paper_split(df, random_state=args.random_state)

    for path_str in [args.train_out, args.test_out, args.manifest_out]:
        ensure_dir(Path(path_str).parent)

    train_df.to_csv(args.train_out, index=False)
    test_df.to_csv(args.test_out, index=False)
    manifest.to_csv(args.manifest_out, index=False)

    print(f"train rows={len(train_df)} test rows={len(test_df)}")
    print(f"train nodules={train_df['group_id'].nunique()} test nodules={test_df['group_id'].nunique()}")


if __name__ == "__main__":
    main()
