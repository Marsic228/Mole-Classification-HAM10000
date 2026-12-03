
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import sklearn

from core.canonical_cv import (
    get_pairwise_metadata,
    checksum,
    DEFAULT_CSV,
)

SPLIT_PATH = Path("splits/d29_pairwise_seed123.csv")
MANIFEST_PATH = SPLIT_PATH.with_suffix(".json")


def freeze_pairwise_splits():
    if SPLIT_PATH.exists() or MANIFEST_PATH.exists():
        raise FileExistsError("D29 split already exists")

    records = []

    for a, b in combinations(range(1, 6), 2):
        train, val, excluded = get_pairwise_metadata(a, b)

        for role, metadata in (
            ("train", train),
            ("val", val),
            ("excluded", excluded),
        ):
            frame = metadata[
                ["image_id", "lesion_id", "dx",
                 "source_split", "canonical_fold"]
            ].copy()

            frame["pair"] = f"{a}_{b}"
            frame["role"] = role
            records.append(frame)

    result = pd.concat(records, ignore_index=True)

    if len(result) != 85300:
        raise ValueError("Unexpected total row count")

    if result.duplicated(["pair", "image_id"]).any():
        raise ValueError("Duplicate pair/image assignment")

    result.to_csv(SPLIT_PATH, index=False, mode="x")

    manifest = {
        "seed": 123,
        "inner_n_splits": 5,
        "n_pairs": 10,
        "n_rows": len(result),
        "sklearn_version": sklearn.__version__,
        "canonical_sha256": checksum(DEFAULT_CSV),
        "pairwise_sha256": checksum(SPLIT_PATH),
    }

    with MANIFEST_PATH.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print(f"PASS: {len(result)} assignments saved")


def load_pairwise_metadata(fold_a, fold_b):
    from core.canonical_cv import (
        verified_assignments,
        check_against_metadata,
    )

    if fold_a == fold_b or not {fold_a, fold_b} <= set(range(1, 6)):
        raise ValueError("Invalid fold pair")

    a, b = sorted((fold_a, fold_b))

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    if checksum(SPLIT_PATH) != manifest["pairwise_sha256"]:
        raise ValueError("Pairwise split hash mismatch")

    if checksum(DEFAULT_CSV) != manifest["canonical_sha256"]:
        raise ValueError("Canonical split hash mismatch")

    assignments, _ = verified_assignments()
    check_against_metadata(assignments)

    data = pd.read_csv(SPLIT_PATH)

    pair = data.loc[data["pair"] == f"{a}_{b}"].copy()

    if pair["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs")

    if set(pair["image_id"]) != set(assignments):
        raise ValueError("Image IDs mismatch")

    for row in pair.itertuples(index=False):
        original = assignments[row.image_id]

        if (
            row.lesion_id != original["lesion_id"]
            or row.dx != original["dx"]
            or row.source_split != original["source_split"]
            or row.canonical_fold != original["fold"]
        ):
            raise ValueError("Canonical metadata mismatch")

    if set(pair["role"]) != {"train", "val", "excluded"}:
        raise ValueError("Invalid split roles")

    train = pair.loc[pair["role"] == "train"].copy()
    val = pair.loc[pair["role"] == "val"].copy()
    excluded = pair.loc[pair["role"] == "excluded"].copy()

    if not pair["role"].eq("excluded").equals(
        pair["canonical_fold"].isin([a, b])
    ):
        raise ValueError("Incorrect fold exclusion")

    parts = (train, val, excluded)

    for i, left in enumerate(parts):
        for right in parts[i + 1:]:
            if set(left["lesion_id"]) & set(right["lesion_id"]):
                raise ValueError("Lesion leakage detected")

    return train, val, excluded


if __name__ == "__main__":
    freeze_pairwise_splits()
