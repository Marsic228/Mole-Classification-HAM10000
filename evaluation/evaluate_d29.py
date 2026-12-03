
import json
from pathlib import Path

import torch

import numpy as np
import pandas as pd

from torchvision.models import ConvNeXt_Tiny_Weights
from core.cross_validation_dataset import CrossValidationDataset

from evaluation.compare_predicted_roi import (
    CLASSES,
    evaluate,
    load_metadata,
    validate_pairs,
    select_device,
)

from evaluation.compare_roi_loss import metrics

from core.canonical_cv import checksum, DEFAULT_CSV
from core.d29_splits import SPLIT_PATH

from evaluation.compare_predicted_roi import build_model

RUN_NAME = "convnext_tiny_natural_ce_predicted_roi_d29_seed123"


def verify_checkpoints(fold):
    prefix = f"{RUN_NAME}_fold{fold}"

    summary = json.loads(
        Path(f"reports/{prefix}_best_summary.json")
        .read_text(encoding="utf-8")
    )

    history = json.loads(
        Path(f"reports/{prefix}_training_history.json")
        .read_text(encoding="utf-8")
    )

    expected_provenance = {
        "experiment": "D29",
        "fold": fold,
        "canonical_sha256": checksum(DEFAULT_CSV),
        "pairwise_sha256": checksum(SPLIT_PATH),
        "roi_manifest_sha256": checksum(
            Path("reports/segmentation/d29_roi_export_v1/manifest.csv")
        ),
        "preflight": False,
        "primary_selection": "reference_roi",
        "secondary_selection": "predicted_roi",
    }

    if summary["provenance"] != expected_provenance:
        raise ValueError("Summary provenance mismatch")

    modes = (
        ("reference", "best", "val_macro_f1",
         "best_epoch", "best_macro_f1"),
        ("predicted", "best_predicted", "pred_val_macro_f1",
         "best_pred_epoch", "best_pred_macro_f1"),
    )

    results = {}

    for mode, suffix, metric, epoch_key, score_key in modes:
        path = Path(f"checkpoints/{prefix}_{suffix}.pt")

        best = max(history, key=lambda row: row[metric])

        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True
        )

        if (
            checkpoint["epoch"] != best["epoch"]
            or summary[epoch_key] != best["epoch"]
            or summary[score_key] != best[metric]
            or checkpoint["metrics"] != best
            or best["provenance"] != expected_provenance
        ):
            raise ValueError(f"Fold {fold}: {mode} mismatch")

        del checkpoint

        model = build_model(path, torch.device("cpu"))
        del model

        results[mode] = {
            "path": path.as_posix(),
            "sha256": checksum(path),
            "epoch": best["epoch"],
            "metrics": best,
        }

        print(
            f"PASS: Fold {fold} | {mode} | "
            f"epoch={best['epoch']} | F1={best[metric]:.6f}"
        )

    return results


def evaluate_fold(fold):
    checkpoints = verify_checkpoints(fold)

    val = load_metadata(fold)
    transform = ConvNeXt_Tiny_Weights.DEFAULT.transforms()

    reference = CrossValidationDataset(
        val,
        "data/processed_roi_margin15_v1",
        transform=transform
    )

    predicted_metadata = val.copy()
    predicted_metadata["source_split"] = "val"

    predicted = CrossValidationDataset(
        predicted_metadata,
        f"data/processed_roi_predicted_fold{fold}_v1",
        transform=transform
    )

    validate_pairs(val, reference, predicted)

    device = select_device("cuda")

    expected_labels = np.array([
        CLASSES.index(dx) for dx in val["dx"]
    ])

    frame = pd.DataFrame({
        "image_id": val["image_id"],
        "lesion_id": val["lesion_id"],
        "fold": fold,
        "dx": val["dx"],
        "true_label": expected_labels,
    })

    results = {}

    for mode, checkpoint in checkpoints.items():
        model = build_model(
            Path(checkpoint["path"]), device
        )

        results[mode] = {
            "checkpoint": checkpoint["path"],
            "checkpoint_sha256": checkpoint["sha256"],
            "epoch": checkpoint["epoch"],
        }

        for source, dataset, metric_key in (
            ("reference", reference, "val_macro_f1"),
            ("predicted", predicted, "pred_val_macro_f1"),
        ):
            y, predictions = evaluate(
                dataset, model, device
            )

            if not np.array_equal(y, expected_labels):
                raise ValueError("Label mismatch")

            scores = metrics(y, predictions)

            saved_f1 = checkpoint["metrics"][metric_key]

            if abs(scores["macro_f1"] - saved_f1) > 0.003:
                raise ValueError(
                    f"Replay mismatch: {mode}/{source}"
                )

            results[mode][source] = scores
            frame[f"{mode}_{source}"] = predictions

            print(
                f"Fold {fold} | {mode}/{source} | "
                f"F1={scores['macro_f1']:.6f} | "
                f"mel F1={scores['per_class']['mel']['f1']:.6f}"
            )

        del model
        torch.cuda.empty_cache()

    return results, frame


def save_fold_evaluation(fold):
    output_dir = Path("reports/d29_evaluation")
    csv_path = output_dir / f"fold{fold}.csv"
    json_path = output_dir / f"fold{fold}.json"

    if csv_path.exists() or json_path.exists():
        raise FileExistsError(f"Fold {fold} results already exist")

    results, frame = evaluate_fold(fold)

    report = {
        "experiment": "D29",
        "fold": fold,
        "n_validation": len(frame),
        "class_order": CLASSES,
        "canonical_sha256": checksum(DEFAULT_CSV),
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)

    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"PASS: Fold {fold} evaluation saved")


def aggregate_evaluation():
    output_dir = Path("reports/d29_evaluation")
    output_path = output_dir / "summary.json"

    if output_path.exists():
        raise FileExistsError("Summary already exists")

    frames = []
    reports = []

    columns = [
        "reference_reference",
        "reference_predicted",
        "predicted_reference",
        "predicted_predicted",
    ]

    canonical_hash = checksum(DEFAULT_CSV)

    for fold in range(1, 6):
        frame = pd.read_csv(output_dir / f"fold{fold}.csv")
        report = json.loads(
            (output_dir / f"fold{fold}.json")
            .read_text(encoding="utf-8")
        )

        val = load_metadata(fold)
        keys = ["image_id", "lesion_id", "dx"]

        if (
            report["experiment"] != "D29"
            or report["fold"] != fold
            or report["canonical_sha256"] != canonical_hash
            or report["class_order"] != CLASSES
            or report["n_validation"] != len(val)
            or not frame["fold"].eq(fold).all()
            or not frame[keys].equals(val[keys])
            or not np.array_equal(
                frame["true_label"],
                [CLASSES.index(dx) for dx in val["dx"]]
            )
        ):
            raise ValueError(f"Fold {fold}: metadata mismatch")

        for column in columns:
            mode, source = column.split("_")

            if not frame[column].isin(range(7)).all():
                raise ValueError("Invalid predicted labels")

            scores = metrics(
                frame["true_label"], frame[column]
            )

            if scores != report["results"][mode][source]:
                raise ValueError(
                    f"Fold {fold}: {column} metrics mismatch"
                )

        frames.append(frame)
        reports.append(report)

    oof = pd.concat(frames, ignore_index=True)

    if (
        len(oof) != 8530
        or oof["image_id"].duplicated().any()
        or oof["lesion_id"].nunique() != 6349
        or oof.groupby("lesion_id")["fold"].nunique().max() != 1
    ):
        raise ValueError("Invalid OOF coverage")

    summary = {
        "experiment": "D29",
        "canonical_sha256": canonical_hash,
        "class_order": CLASSES,
        "n_images": len(oof),
        "n_lesions": int(oof["lesion_id"].nunique()),
        "results": {},
    }

    for column in columns:
        mode, source = column.split("_")

        fold_scores = [
            report["results"][mode][source]["macro_f1"]
            for report in reports
        ]

        summary["results"][column] = {
            "fold_macro_f1": fold_scores,
            "mean_macro_f1": float(np.mean(fold_scores)),
            "sample_sd_macro_f1": float(
                np.std(fold_scores, ddof=1)
            ),
            "mean_per_class_f1": {
                name: float(np.mean([
                    report["results"][mode][source]
                    ["per_class"][name]["f1"]
                    for report in reports
                ]))
                for name in CLASSES
            },
            "pooled_oof": metrics(
                oof["true_label"], oof[column]
            ),
        }

        result = summary["results"][column]

        print(
            f"{column}: "
            f"{result['mean_macro_f1']:.6f} +/- "
            f"{result['sample_sd_macro_f1']:.6f} | "
            f"OOF={result['pooled_oof']['macro_f1']:.6f}"
        )

    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("PASS: D29 aggregation completed")



