
import json
from pathlib import Path
from collections import Counter

import torch
from PIL import Image

from core.canonical_cv import checksum, DEFAULT_CSV
from core.d29_splits import (
    load_pairwise_metadata,
    SPLIT_PATH,
)
from evaluation.export_predicted_roi import (
    build_model,
    predict_crop,
)


def verify_checkpoint(checkpoint_path, summary_path, pair):
    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    expected = {
        "experiment": "D29",
        "excluded_folds": sorted(pair),
        "pairwise_sha256": checksum(SPLIT_PATH),
        "canonical_sha256": checksum(DEFAULT_CSV),
    }

    if checkpoint["d29_provenance"] != expected:
        raise ValueError("Checkpoint provenance mismatch")

    if summary["provenance"] != expected:
        raise ValueError("Summary provenance mismatch")

    if checksum(checkpoint_path) != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")

    if checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Checkpoint epoch mismatch")

    if checkpoint["mean_dice"] != summary["best_dice"]:
        raise ValueError("Checkpoint Dice mismatch")

    
    expected_config = {
        "input_size": [192, 256],
        "batch_size": 4,
        "learning_rate": 1e-3,
        "loss": "BCE + soft Dice",
        "threshold": 0.5,
    }

    if checkpoint["config"] != expected_config:
        raise ValueError("Training configuration mismatch")

    if checkpoint["seed"] != 123:
        raise ValueError("Seed mismatch")


    return summary


def run_preflight():
    pair = (1, 2)

    _, _, excluded = load_pairwise_metadata(*pair)

    name = "small_unet_d29_pair1_2_seed123_preflight_e1_w4"

    checkpoint_path = Path(
        f"checkpoints/segmentation/{name}_best.pt"
    )

    summary_path = Path(
        f"reports/segmentation/{name}/run_summary.json"
    )

    summary = verify_checkpoint(
        checkpoint_path, summary_path, pair
    )

    if not summary["preflight"] or summary["num_workers"] != 4:
        raise ValueError("Unexpected preflight configuration")

    print("PASS: checkpoint provenance")

    device = torch.device("cuda")
    model = build_model(checkpoint_path, device)

    print("PASS: model loaded")

    samples = (
        excluded.sort_values("image_id")
        .groupby("canonical_fold")
        .head(4)
    )

    output_root = Path("data/d29_roi_export_preflight_w4")
    output_root.mkdir(parents=True, exist_ok=False)

    statuses = Counter()

    with torch.inference_mode():
        for row in samples.itertuples(index=False):
            with Image.open(
                Path("data/images") / f"{row.image_id}.jpg"
            ) as source:
                image = source.convert("RGB")

            cropped, status, _, _ = predict_crop(
                image, model, device
            )

            destination = (
                output_root
                / row.source_split
                / row.dx
                / f"{row.image_id}_224x224.jpg"
            )

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            cropped.resize((224, 224)).save(destination)

            with Image.open(destination) as exported:
                exported.load()
                if exported.size != (224, 224):
                    raise ValueError("Incorrect ROI size")

            statuses[status] += 1

    if len(samples) != 8 or sum(statuses.values()) != 8:
        raise ValueError("Incorrect export count")

    print("PASS: 8 ROI images exported")
    print("Crop statuses:", dict(statuses))


def verify_production_checkpoints():
    from itertools import combinations
    import pandas as pd

    device = torch.device("cpu")

    for a, b in combinations(range(1, 6), 2):
        pair = (a, b)
        name = f"small_unet_d29_pair{a}_{b}_seed123"

        checkpoint_path = Path(
            f"checkpoints/segmentation/{name}_best.pt"
        )
        report_dir = Path(
            f"reports/segmentation/{name}"
        )

        _, val, _ = load_pairwise_metadata(*pair)

        summary = verify_checkpoint(
            checkpoint_path,
            report_dir / "run_summary.json",
            pair,
        )

        if (
            summary["preflight"]
            or summary["num_workers"] != 4
            or summary["max_epochs"] != 12
        ):
            raise ValueError(f"{pair}: configuration mismatch")

        records = pd.read_csv(
            report_dir / "best_validation_per_image.csv"
        )

        if (
            records["image_id"].duplicated().any()
            or set(records["image_id"]) != set(val["image_id"])
        ):
            raise ValueError(f"{pair}: validation IDs mismatch")

        history = json.loads(
            (report_dir / "history.json").read_text(
                encoding="utf-8"
            )
        )

        best_dice = -1.0
        best_epoch = None

        for record in history:
            if record["mean_dice"] > best_dice + 1e-4:
                best_dice = record["mean_dice"]
                best_epoch = record["epoch"]

        if (
            best_epoch != summary["best_epoch"]
            or best_dice != summary["best_dice"]
        ):
            raise ValueError(f"{pair}: selection mismatch")

        model = build_model(checkpoint_path, device)
        del model

        print(
            f"PASS: pair {a}-{b} | "
            f"val={len(val)} | "
            f"epoch={best_epoch} | "
            f"Dice={best_dice:.4f}"
        )

    print("PASS: all 10 production checkpoints")


def build_export_plan(allow_existing=False):
    from itertools import combinations
    from core.canonical_cv import get_fold_metadata

    output_root = Path("data/processed_roi_d29_training_v1")

    if output_root.exists() and not allow_existing:
        raise FileExistsError("D29 output root already exists")

    plan = {}
    actual = set()
    expected = set()

    for fold in range(1, 6):
        train, _ = get_fold_metadata(fold)

        for row in train.itertuples(index=False):
            expected.add(
                output_root / f"fold{fold}"
                / row.source_split / row.dx
                / f"{row.image_id}_224x224.jpg"
            )

    for a, b in combinations(range(1, 6), 2):
        _, _, excluded = load_pairwise_metadata(a, b)
        plan[(a, b)] = []

        for row in excluded.itertuples(index=False):
            if row.canonical_fold not in (a, b):
                raise ValueError("Unexpected source fold")

            target_fold = b if row.canonical_fold == a else a

            source = Path("data/images") / f"{row.image_id}.jpg"

            destination = (
                output_root / f"fold{target_fold}"
                / row.source_split / row.dx
                / f"{row.image_id}_224x224.jpg"
            )

            if not source.is_file():
                raise FileNotFoundError(source)

            if destination in actual:
                raise ValueError("Duplicate destination")

            actual.add(destination)
            plan[(a, b)].append((source, destination))

        print(f"Pair {a}-{b}: {len(plan[(a, b)])} crops")

    if actual != expected or len(actual) != 34120:
        raise ValueError("Export coverage mismatch")

    print(f"PASS: {len(actual)} planned crops")

    return plan


def export_production_rois():
    import csv

    output_root = Path("data/processed_roi_d29_training_v1")
    report_dir = Path("reports/segmentation/d29_roi_export_v1")

    if report_dir.exists():
        raise FileExistsError(report_dir)

    verify_production_checkpoints()
    plan = build_export_plan()

    device = torch.device("cuda")
    output_root.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)

    results = []

    for (a, b), items in plan.items():
        name = f"small_unet_d29_pair{a}_{b}_seed123"
        checkpoint = Path(
            f"checkpoints/segmentation/{name}_best.pt"
        )

        model = build_model(checkpoint, device)
        checkpoint_hash = checksum(checkpoint)
        statuses = Counter()

        with torch.inference_mode():
            for i, (source, destination) in enumerate(items, 1):
                with Image.open(source) as raw:
                    image = raw.convert("RGB")

                cropped, status, _, _ = predict_crop(
                    image, model, device
                )

                destination.parent.mkdir(
                    parents=True, exist_ok=True
                )

                if destination.exists():
                    raise FileExistsError(destination)

                cropped.resize((224, 224)).save(destination)

                statuses[status] += 1

                results.append({
                    "image_id": source.stem,
                    "pair": f"{a}-{b}",
                    "target_fold": destination.relative_to(
                        output_root
                    ).parts[0],
                    "path": destination.as_posix(),
                    "status": status,
                    "checkpoint_sha256": checkpoint_hash,
                    "crop_sha256": checksum(destination),
                })

                if i % 500 == 0 or i == len(items):
                    print(f"Pair {a}-{b}: {i}/{len(items)}")

        del model
        print(f"Pair {a}-{b} statuses: {dict(statuses)}")

    expected = {
        destination
        for items in plan.values()
        for _, destination in items
    }

    actual = {
        path for path in output_root.rglob("*")
        if path.is_file()
    }

    if actual != expected or len(results) != 34120:
        raise ValueError("Export coverage mismatch")

    with (report_dir / "manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print("PASS: 34120 ROIs exported")
    print("Overall statuses:", dict(
        Counter(row["status"] for row in results)
    ))


def verify_exported_rois():
    import csv

    output_root = Path("data/processed_roi_d29_training_v1")
    report_dir = Path("reports/segmentation/d29_roi_export_v1")

    plan = build_export_plan(allow_existing=True)
    expected = {}

    for (a, b), items in plan.items():
        name = f"small_unet_d29_pair{a}_{b}_seed123"
        checkpoint = Path(
            f"checkpoints/segmentation/{name}_best.pt"
        )
        checkpoint_hash = checksum(checkpoint)

        for source, destination in items:
            expected[destination.as_posix()] = (
                source.stem,
                f"{a}-{b}",
                destination.relative_to(output_root).parts[0],
                checkpoint_hash,
            )

    with (report_dir / "manifest.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        records = list(csv.DictReader(handle))

    paths = [row["path"] for row in records]

    if len(paths) != 34120 or set(paths) != set(expected):
        raise ValueError("Manifest coverage mismatch")

    actual = {
        path.as_posix()
        for path in output_root.rglob("*")
        if path.is_file()
    }

    if actual != set(expected):
        raise ValueError("File coverage mismatch")

    fold_counts = Counter()
    statuses = Counter()

    for i, row in enumerate(records, 1):
        path = Path(row["path"])

        identity = (
            row["image_id"],
            row["pair"],
            row["target_fold"],
            row["checkpoint_sha256"],
        )

        if identity != expected[row["path"]]:
            raise ValueError(f"Provenance mismatch: {path}")

        if checksum(path) != row["crop_sha256"]:
            raise ValueError(f"Hash mismatch: {path}")

        with Image.open(path) as image:
            image.load()

            if (
                image.size != (224, 224)
                or image.mode != "RGB"
                or image.format != "JPEG"
            ):
                raise ValueError(f"Invalid image: {path}")

        fold_counts[row["target_fold"]] += 1
        statuses[row["status"]] += 1

        if i % 5000 == 0:
            print(f"Verified {i}/34120")

    print("Fold counts:", dict(sorted(fold_counts.items())))
    print("Statuses:", dict(statuses))
    print("PASS: all 34120 exported ROIs verified")


if __name__ == "__main__":
    run_preflight()

