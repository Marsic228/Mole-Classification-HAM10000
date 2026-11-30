from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from evaluation.compare_predicted_roi import (
    CLASSES,
    REPO_ROOT,
    build_model,
    evaluate,
    load_metadata,
    macro_f1,
    select_device,
    validate_pairs,
    verify_checkpoint,
)
from core.cross_validation_dataset import CrossValidationDataset

MODES = ("ce", "scaled_ce", "ldam")

EXPECTED_MARGINS = {
    "scaled_ce": 0.0,
    "ldam": 0.5,
}


def cli():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold", type=int,
        choices=range(1, 6), required=True
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    return parser.parse_args()


def full_path(path):
    return (REPO_ROOT / path).resolve()


def relative_path(path):
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("Inputs and outputs must be inside the repository") from exc


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(y, predictions):
    prec, rec, f1, support = precision_recall_fscore_support(
        y, predictions, labels=list(range(7)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(macro_f1(y, predictions)),
        "per_class": {
            name: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i, name in enumerate(CLASSES)
        },
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=list(range(7))
        ).tolist(),
    }


def config(args):
    fold = args.fold

    names = {
        "ce": "convnext_tiny_natural_ce_roi_margin15_seed123",
        "scaled_ce": "convnext_tiny_roi_scaled_ce_s30_seed123",
        "ldam": "convnext_tiny_roi_ldam_m05_s30_seed123",
    }

    paths = {}

    for mode, run in names.items():
        if args.preflight and mode != "ce":
            run += "_preflight_e1"

        paths[mode] = {
            "checkpoint": full_path(
                Path(f"checkpoints/{run}_fold{fold}_best.pt")
            ),
            "summary": full_path(
                Path(f"reports/{run}_fold{fold}_best_summary.json")
            ),
        }

    paths["reference_root"] = full_path(
        Path("data/processed_roi_margin15_v1")
    )

    paths["predicted_root"] = full_path(
        Path(f"data/processed_roi_predicted_fold{fold}_v1")
    )

    suffix = "_preflight" if args.preflight else ""

    paths["output_prefix"] = full_path(
        Path(f"reports/roi_loss/d28_fold{fold}{suffix}")
    )

    return paths


def preflight(args, paths):
    out = paths["output_prefix"]
    csv_path, json_path = out.with_suffix(".csv"), out.with_suffix(".json")
    if not out.is_relative_to(REPO_ROOT / "reports"):
        raise ValueError("Output must be under the repository reports/ directory")
    if csv_path.exists() or json_path.exists():
        raise FileExistsError("Comparison output already exists; choose a new --output-prefix")

    for key in ("reference_root", "predicted_root"):
        if not paths[key].is_dir():
            raise FileNotFoundError(f"Missing input directory: {relative_path(paths[key])}")

    fold = args.fold
    summaries = {}

    for mode in MODES:
        item = paths[mode]

        for kind, path in item.items():
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {mode} {kind}: {relative_path(path)}"
                )

        summary = json.loads(
            item["summary"].read_text(encoding="utf-8")
        )

        if int(summary["fold"]) != fold:
            raise ValueError(f"{mode}: wrong fold")

        if int(summary["best_epoch"]) < 1:
            raise ValueError(f"{mode}: invalid best epoch")

        if not np.isfinite(float(summary["best_macro_f1"])):
            raise ValueError(f"{mode}: non-finite macro F1")

        if mode == "ce":
            verify_checkpoint(item["checkpoint"], fold)
        else:
            if (
                summary["training_loss"] != mode
                or summary["ldam_max_m"] != EXPECTED_MARGINS[mode]
                or summary["ldam_scale"] != 30.0
                or summary["preflight"] != args.preflight
                or summary["class_order"] != list(CLASSES)
            ):
                raise ValueError(
                    f"{mode}: configuration mismatch"
                )

            if args.preflight and summary["epochs_completed"] != 1:
                raise ValueError(f"{mode}: invalid preflight")

        summaries[mode] = summary

    val = load_metadata(fold)
    if val["image_id"].duplicated().any() or val["lesion_id"].isna().any():
        raise ValueError("Invalid canonical validation metadata")
    reference = CrossValidationDataset(val, paths["reference_root"])
    predicted_metadata = val.copy()
    predicted_metadata["source_split"] = "val"
    predicted = CrossValidationDataset(predicted_metadata, paths["predicted_root"])
    validate_pairs(val, reference, predicted)
    select_device(args.device)
    return val, reference, predicted, summaries, csv_path, json_path


def main():
    args = cli()
    paths = config(args)
    val, reference, predicted, summaries, csv_path, json_path = preflight(args, paths)

    if args.dry_run:
        print(f"PASS: Fold {args.fold}; {len(val)} matched, ordered validation IDs.")
        for mode in MODES:
            print(f"{mode}: best epoch {summaries[mode]['best_epoch']}; "
                  f"best macro F1 {summaries[mode]['best_macro_f1']:.4f}")
        print("Predicted ROI source:", relative_path(paths["predicted_root"]))
        print("Output prefix:", relative_path(paths["output_prefix"]))
        print("No inference or file writes performed.")
        return

    from torchvision.models import ConvNeXt_Tiny_Weights

    transforms = ConvNeXt_Tiny_Weights.DEFAULT.transforms()
    reference.transform = transforms
    predicted.transform = transforms
    device = select_device(args.device)

    results = {}
    pred_arrays = {}
    y_final = None
    for mode in MODES:
        ckpt_path = paths[mode]["checkpoint"]
        import torch
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        saved_epoch = int(checkpoint["epoch"])
        saved_f1 = float(checkpoint["metrics"]["val_macro_f1"])
        expected_epoch = int(summaries[mode]["best_epoch"])
        expected_f1 = float(summaries[mode]["best_macro_f1"])
        if saved_epoch != expected_epoch or abs(saved_f1 - expected_f1) > 1e-5:
            raise ValueError(f"{mode}: checkpoint epoch/score differs from best summary")

        model = build_model(ckpt_path, device)
        y_ref, p_ref = evaluate(reference, model, device)
        y_pred, p_pred = evaluate(predicted, model, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not np.array_equal(y_ref, y_pred):
            raise ValueError(f"{mode}: labels changed between ROI sources")
        if y_final is not None and not np.array_equal(y_final, y_ref):
            raise ValueError("Labels changed between model evaluations")
        y_final = y_ref

        reference_metrics = metrics(y_ref, p_ref)
        predicted_metrics = metrics(y_ref, p_pred)
        if abs(reference_metrics["macro_f1"] - expected_f1) > 0.003:
            raise ValueError(
                f"{mode}: reference replay F1 {reference_metrics['macro_f1']:.6f} "
                f"does not match selected F1 {expected_f1:.6f}"
            )

        results[mode] = {
            "checkpoint": relative_path(ckpt_path),
            "checkpoint_sha256": checksum(ckpt_path),
            "selected_epoch": saved_epoch,
            "selected_reference_f1": expected_f1,
            "reference": reference_metrics,
            "predicted": predicted_metrics,
            "predicted_minus_reference_f1": (
                predicted_metrics["macro_f1"] - reference_metrics["macro_f1"]
            ),
            "changed_predictions_reference_to_predicted": int((p_ref != p_pred).sum()),
            "corrected_errors_reference_to_predicted": int(
                ((p_ref != y_ref) & (p_pred == y_ref)).sum()
            ),
            "new_errors_reference_to_predicted": int(
                ((p_ref == y_ref) & (p_pred != y_ref)).sum()
            ),
        }
        pred_arrays[mode] = {"reference": p_ref, "predicted": p_pred}
        print(
            f"{mode}: reference F1={reference_metrics['macro_f1']:.4f}, "
            f"predicted-mask F1={predicted_metrics['macro_f1']:.4f}, "
            f"shift={results[mode]['predicted_minus_reference_f1']:+.4f}"
        )

    comparison = {}

    for baseline, candidate in (
        ("ce", "scaled_ce"),
        ("scaled_ce", "ldam"),
        ("ce", "ldam"),
    ):
        base = pred_arrays[baseline]["predicted"]
        new = pred_arrays[candidate]["predicted"]

        comparison[f"{candidate}_minus_{baseline}"] = {
            "delta_predicted_macro_f1": (
                results[candidate]["predicted"]["macro_f1"]
                - results[baseline]["predicted"]["macro_f1"]
            ),
            "delta_reference_macro_f1": (
                results[candidate]["reference"]["macro_f1"]
                - results[baseline]["reference"]["macro_f1"]
            ),
            "changed_predictions": int((base != new).sum()),
            "corrected_errors": int(
                ((base != y_final) & (new == y_final)).sum()
            ),
            "new_errors": int(
                ((base == y_final) & (new != y_final)).sum()
            ),
        }

    report = {
        "fold": args.fold,
        "n_validation": len(val),
        "class_order": CLASSES,
        "reference_root": relative_path(paths["reference_root"]),
        "predicted_root": relative_path(paths["predicted_root"]),
        "results": results,
        "comparison": comparison,
        "preflight": args.preflight,
        "limits": "Fold-specific development evaluation, not an independent test.",
    }
    
    frame = pd.DataFrame({
        "image_id": val["image_id"].to_numpy(),
        "lesion_id": val["lesion_id"].to_numpy(),
        "dx": val["dx"].to_numpy(),
        "true_label": [CLASSES[int(i)] for i in y_final],
    })

    for mode in MODES:
        for source in ("reference", "predicted"):
            frame[f"{mode}_{source}"] = [
                CLASSES[int(i)]
                for i in pred_arrays[mode][source]
            ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    for name, values in comparison.items():
        delta = values["delta_predicted_macro_f1"]
        print(f"{name}: {delta:+.4f} macro F1")
        print("Changed predictions:", values["changed_predictions"])
    print("Saved:", relative_path(csv_path), "and", relative_path(json_path))


if __name__ == "__main__":
    main()
