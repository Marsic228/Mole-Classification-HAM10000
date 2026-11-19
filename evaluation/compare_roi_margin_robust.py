"""Compare fixed-15% and jitter-10%-20% ConvNeXt checkpoints on paired Fold ROIs.

Run from repository root:
    python -m evaluation.compare_roi_margin_robust --fold 1 --dry-run
    python -m evaluation.compare_roi_margin_robust --fold 1

Uses the existing D23 held-out predicted-mask JPEGs.
Does not change historical D22 evaluation, checkpoints, or inputs.
"""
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
)
from core.cross_validation_dataset import CrossValidationDataset


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--reference-root", type=Path,
                        default=Path("data/processed_roi_margin15_v1"))
    parser.add_argument("--predicted-root", type=Path, default=None)
    parser.add_argument("--control-checkpoint", type=Path, default=None)
    parser.add_argument("--jitter-checkpoint", type=Path, default=None)
    parser.add_argument("--control-summary", type=Path, default=None)
    parser.add_argument("--jitter-summary", type=Path, default=None)
    parser.add_argument("--output-prefix", type=Path, default=None)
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
        "fixed15": "convnext_tiny_roi_jpeg_fixed15_seed123",
        "jitter10to20": "convnext_tiny_roi_jpeg_jitter10to20_seed123",
    }
    base = {
        "fixed15": (args.control_checkpoint, args.control_summary),
        "jitter10to20": (args.jitter_checkpoint, args.jitter_summary),
    }
    paths = {}
    for name, (ckpt, summary) in base.items():
        run = names[name]
        paths[name] = {
            "checkpoint": full_path(
                ckpt or Path(f"checkpoints/{run}_fold{fold}_best.pt")
            ),
            "summary": full_path(
                summary or Path(f"reports/{run}_fold{fold}_best_summary.json")
            ),
        }
    paths["reference_root"] = full_path(args.reference_root)
    paths["predicted_root"] = full_path(
        args.predicted_root or Path(f"data/processed_roi_predicted_fold{fold}_v1")
    )
    paths["output_prefix"] = full_path(
        args.output_prefix or Path(
            f"reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold{fold}"
        )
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
    for mode in ("fixed15", "jitter10to20"):
        item = paths[mode]
        for kind, path in item.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing {mode} {kind}: {relative_path(path)}")
        summary = json.loads(item["summary"].read_text(encoding="utf-8"))
        if int(summary["fold"]) != fold:
            raise ValueError(f"{mode}: wrong fold in best_summary")
        if int(summary["best_epoch"]) < 1:
            raise ValueError(f"{mode}: invalid best epoch")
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
        for mode in ("fixed15", "jitter10to20"):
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
    for mode in ("fixed15", "jitter10to20"):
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

    fixed = pred_arrays["fixed15"]["predicted"]
    jitter = pred_arrays["jitter10to20"]["predicted"]
    delta = (
        results["jitter10to20"]["predicted"]["macro_f1"]
        - results["fixed15"]["predicted"]["macro_f1"]
    )
    comparison = {
        "jitter_minus_fixed_predicted_macro_f1": float(delta),
        "jitter_minus_fixed_reference_macro_f1": float(
            results["jitter10to20"]["reference"]["macro_f1"]
            - results["fixed15"]["reference"]["macro_f1"]
        ),
        "jitter_minus_fixed_shift": float(
            results["jitter10to20"]["predicted_minus_reference_f1"]
            - results["fixed15"]["predicted_minus_reference_f1"]
        ),
        "predicted_mask_changed_predictions": int((fixed != jitter).sum()),
        "predicted_mask_errors_corrected_by_jitter": int(
            ((fixed != y_final) & (jitter == y_final)).sum()
        ),
        "predicted_mask_new_errors_from_jitter": int(
            ((fixed == y_final) & (jitter != y_final)).sum()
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
        "limits": "Fold-specific development evaluation, not an independent test.",
    }
    frame = pd.DataFrame({
        "image_id": val["image_id"].to_numpy(),
        "lesion_id": val["lesion_id"].to_numpy(),
        "dx": val["dx"].to_numpy(),
        "true_label": [CLASSES[int(i)] for i in y_final],
        "fixed15_reference": [CLASSES[int(i)] for i in pred_arrays["fixed15"]["reference"]],
        "fixed15_predicted": [CLASSES[int(i)] for i in fixed],
        "jitter_reference": [CLASSES[int(i)] for i in pred_arrays["jitter10to20"]["reference"]],
        "jitter_predicted": [CLASSES[int(i)] for i in jitter],
    })
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False)
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    print(f"Jitter minus fixed on predicted-mask images: {delta:+.4f} macro F1")
    print("Paired predicted-mask changes:", comparison["predicted_mask_changed_predictions"])
    print("Saved:", relative_path(csv_path), "and", relative_path(json_path))


if __name__ == "__main__":
    main()
