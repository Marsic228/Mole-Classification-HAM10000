"""Verify and aggregate D28 saved evidence without training or inference.

Run from the repository root with the original analysis environment:
    python -B -m evaluation.aggregate_roi_loss
Existing outputs are never overwritten. See the generated methods/limits fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.canonical_cv import CLASS_ORDER, check_against_metadata, verified_assignments

ROOT = Path(__file__).resolve().parents[1]
MODES = ("ce", "scaled_ce", "ldam")
SOURCES = ("reference", "predicted")
VARIANTS = ("left", "right", "up", "down", "scale_0p9", "scale_1p1")
PAIRS = ((0, 1), (0, 2), (1, 2))
RUNS = (
    "convnext_tiny_natural_ce_roi_margin15_seed123",
    "convnext_tiny_roi_scaled_ce_s30_seed123",
    "convnext_tiny_roi_ldam_m05_s30_seed123",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def close(actual, expected):
    require(np.allclose(actual, expected, rtol=0, atol=1e-12), "Numerical evidence mismatch")


def encode(values):
    result = pd.Series(values).map(dict(zip(CLASS_ORDER, range(7))))
    require(result.notna().all(), "Unknown class label")
    return result.to_numpy(dtype=int)


def confusion(labels, predictions):
    return np.bincount(7 * np.asarray(labels, dtype=int) + np.asarray(predictions, dtype=int),
                       minlength=49).reshape(7, 7)


def scores(matrices):
    diagonal = np.diagonal(matrices, axis1=-2, axis2=-1)
    support = matrices.sum(axis=-1)
    predicted = matrices.sum(axis=-2)
    denominator = support + predicted
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                   where=denominator != 0)
    accuracy = diagonal.sum(axis=-1) / support.sum(axis=-1)
    return np.stack((f1.mean(axis=-1), accuracy), axis=-1)


def metrics(labels, predictions):
    matrix = confusion(labels, predictions)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diagonal = matrix.diagonal()
    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(7), where=denominator != 0)
    values = scores(matrix)
    return {
        "macro_f1": float(values[0]), "accuracy": float(values[1]),
        "confusion_matrix": matrix.tolist(),
        "per_class": {name: {"precision": float(divide(diagonal, predicted)[index]),
                             "recall": float(divide(diagonal, support)[index]),
                             "f1": float(divide(2 * diagonal, support + predicted)[index]),
                             "support": int(support[index])}
                      for index, name in enumerate(CLASS_ORDER)},
    }


def mean_sd(values):
    values = np.asarray(values)
    return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1))}


def transition(labels, baseline, variant):
    return np.stack((baseline != variant,
                     (baseline == labels) & (variant != labels),
                     (baseline != labels) & (variant == labels)), axis=-1)


def verify_metrics(labels, predictions, saved):
    actual = metrics(labels, predictions)
    for key in ("macro_f1", "accuracy", "confusion_matrix"):
        close(actual[key], saved[key])
    for name in CLASS_ORDER:
        for key in ("precision", "recall", "f1", "support"):
            close(actual["per_class"][name][key], saved["per_class"][name][key])


def verify_geometry(frame, report, labels, baseline):
    eligible = frame.eligible.to_numpy()
    expected = np.repeat(baseline, 6)
    require(np.array_equal(frame.reference_prediction, expected), "Geometry baseline replay mismatch")
    require(np.array_equal(frame.true_label, np.repeat(labels, 6)), "Geometry true labels mismatch")
    variant = pd.to_numeric(frame.variant_prediction, errors="coerce").to_numpy()
    require(np.isin(variant[eligible], range(7)).all(), "Invalid geometry predictions")
    actual_outcomes = np.where(variant == expected, "unchanged",
                              np.where(expected == np.repeat(labels, 6), "regression",
                                       np.where(variant == np.repeat(labels, 6), "correction",
                                                "wrong_to_other_wrong")))
    require(np.array_equal(frame.outcome[eligible], actual_outcomes[eligible]), "Geometry outcomes mismatch")
    common = eligible.reshape(-1, 6).all(axis=1)
    require(report["common_eligible_population"]["n_images"] == int(common.sum()), "Common support mismatch")
    require(report["common_eligible_population"]["n_lesions"] == frame.loc[
        np.repeat(common, 6), "lesion_id"].nunique(), "Common lesion count mismatch")
    for index, name in enumerate(VARIANTS):
        mask = eligible.reshape(-1, 6)[:, index]
        predictions = variant.reshape(-1, 6)[:, index]
        saved = report["variants"][name]
        change = transition(labels[mask], baseline[mask], predictions[mask])
        require(saved["eligible"] == int(mask.sum()), "Eligible count mismatch")
        require(saved["requested"] == len(labels), "Requested count mismatch")
        require(saved["excluded"] == frame.loc[(frame.variant == name) & ~frame.eligible,
                                                "exclusion_reason"].value_counts().to_dict(), "Exclusions mismatch")
        for position, key in enumerate(("prediction_changes", "regressions", "corrections")):
            close(change[:, position].sum(), saved[key])
        close(scores(confusion(labels[mask], baseline[mask]))[0], saved["reference_macro_f1_matched"])
        actual = metrics(labels[mask], predictions[mask])
        close(actual["macro_f1"], saved["variant_macro_f1_matched"])
        close(actual["macro_f1"] - saved["reference_macro_f1_matched"], saved["delta_macro_f1_matched"])
        for class_name in CLASS_ORDER:
            entry = saved["per_class"][class_name]
            for key in ("support", "recall", "f1"):
                close(actual["per_class"][class_name][key], entry["support" if key == "support" else f"variant_{key}"])
        saved_common = report["common_eligible_population"][name]
        change = transition(labels[common], baseline[common], predictions[common])
        for position, key in enumerate(("flips", "regressions", "corrections")):
            close(change[:, position].sum(), saved_common[key])
        close(scores(confusion(labels[common], predictions[common]))[0]
              - scores(confusion(labels[common], baseline[common]))[0], saved_common["delta_macro_f1"])
    return variant.reshape(-1, 6), common


def load_evidence():
    import torch

    assignments, _ = verified_assignments()
    check_against_metadata(assignments)
    canonical = pd.DataFrame(assignments.values()).set_index("image_id")
    manifest = {item["path"]: item for item in read_json(
        "reports/segmentation/phase1_artifact_manifest.json")["artifacts"]}
    provenance, classification, geometry, verification = {}, [], [], []
    def record(path):
        provenance[path] = checksum(ROOT / path)
    for path in ("splits/ham10000_dev_cv_v1.csv", "splits/ham10000_dev_cv_v1.json",
                 "evaluation/compare_roi_loss.py", "evaluation/roi_loss_geometry.py",
                 "evaluation/roi_geometry_sensitivity.py", "evaluation/aggregate_roi_loss.py",
                 "experiments/convnext/convnext_tiny_cv_train_roi_ldam.py"):
        record(path)
    for fold in range(1, 6):
        prefix = f"reports/roi_loss/d28_fold{fold}"
        frame = pd.read_csv(ROOT / f"{prefix}.csv", dtype=str).sort_values("image_id")
        report = read_json(f"{prefix}.json")
        for extension in ("csv", "json"):
            record(f"{prefix}.{extension}")
        require(frame.image_id.is_unique, "Duplicate classification image IDs")
        ids = frame.image_id.tolist()
        val = canonical[canonical.fold == fold].sort_index()
        require(ids == val.index.tolist(), "Canonical validation image mismatch")
        require(not set(val.lesion_id) & set(canonical[canonical.fold != fold].lesion_id), "Lesion leakage")
        for column in ("lesion_id", "dx"):
            require(frame[column].tolist() == val[column].tolist(), "Canonical metadata mismatch")
        require(frame.true_label.tolist() == val.dx.tolist(), "Class label mismatch")
        require(report["fold"] == fold and not report["preflight"] and
                report["class_order"] == list(CLASS_ORDER) and report["n_validation"] == len(val), "D28 report protocol mismatch")
        labels = encode(frame.true_label)
        predictions = np.stack([np.stack([encode(frame[f"{mode}_{source}"])
                                         for source in SOURCES], axis=1) for mode in MODES], axis=1)
        historical_path = f"reports/segmentation/small_unet_fold{fold}_seed123/classifier_predicted_vs_reference_fold{fold}.csv"
        historical = pd.read_csv(ROOT / historical_path).set_index("image_id").loc[ids]
        record(historical_path)
        require(np.array_equal(historical.true_label, labels), "D23 label mismatch")
        require(np.array_equal(historical.reference_prediction, predictions[:, 0, 0]) and
                np.array_equal(historical.predicted_mask_prediction, predictions[:, 0, 1]), "D23 CE row replay mismatch")
        for mode_index, mode in enumerate(MODES):
            run = RUNS[mode_index]
            summary_path = f"reports/{run}_fold{fold}_best_summary.json"
            history_path = f"reports/{run}_fold{fold}_training_history.json"
            summary, history = read_json(summary_path), read_json(history_path)
            record(summary_path)
            record(history_path)
            best = max(history, key=lambda row: row["val_macro_f1"])
            require(summary["best_epoch"] == best["epoch"], "Selected epoch differs from history")
            close(summary["best_macro_f1"], best["val_macro_f1"])
            require([row["epoch"] for row in history] == list(range(1, len(history) + 1)), "Incomplete history")
            if mode != "ce":
                counts = canonical[canonical.fold != fold].dx.value_counts()
                require(summary["class_order"] == list(CLASS_ORDER) and summary["train_fold_class_counts"] ==
                        [int(counts[name]) for name in CLASS_ORDER], "LDAM training counts mismatch")
                require(summary["training_loss"] == mode and summary["ldam_scale"] == 30 and
                        summary["ldam_max_m"] == (0.5 if mode == "ldam" else 0) and
                        not summary["preflight"] and summary["epochs_completed"] == len(history) and
                        summary["train_seed"] == 123, "Loss protocol mismatch")
                for row in history:
                    epoch_path = f"reports/{run}_fold{fold}_epoch_{row['epoch']}_report.json"
                    require(read_json(epoch_path) == row, "Epoch report/history mismatch")
                    record(epoch_path)
            result = report["results"][mode]
            checkpoint_path = f"checkpoints/{run}_fold{fold}_best.pt"
            require(result["checkpoint"] == checkpoint_path, "Checkpoint identity mismatch")
            record(checkpoint_path)
            require(provenance[checkpoint_path] == result["checkpoint_sha256"], "Checkpoint hash mismatch")
            checkpoint = torch.load(ROOT / checkpoint_path, map_location="meta", weights_only=True, mmap=True)
            require(checkpoint["epoch"] == best["epoch"], "Checkpoint selected epoch mismatch")
            close(checkpoint["metrics"]["val_macro_f1"], best["val_macro_f1"])
            del checkpoint
            require(result["selected_epoch"] == best["epoch"], "Report selected epoch mismatch")
            close(result["selected_reference_f1"], best["val_macro_f1"])
            for source_index, source in enumerate(SOURCES):
                verify_metrics(labels, predictions[:, mode_index, source_index], result[source])
            require(abs(result["reference"]["macro_f1"] - best["val_macro_f1"]) <= 0.003, "Reference F1 replay failed")
            if mode == "ce":
                require(manifest[checkpoint_path]["sha256"] == provenance[checkpoint_path], "D22 manifest mismatch")
            verification.append({"fold": fold, "model": mode, "best_epoch": best["epoch"],
                                 "epochs_completed": len(history), "reference_replay_delta_f1":
                                 result["reference"]["macro_f1"] - best["val_macro_f1"],
                                 "checkpoint_sha256": provenance[checkpoint_path]})
        for baseline_index, candidate_index in PAIRS:
            saved = report["comparison"][f"{MODES[candidate_index]}_minus_{MODES[baseline_index]}"]
            for source_index, source in enumerate(SOURCES):
                close(scores(confusion(labels, predictions[:, candidate_index, source_index]))[0]
                      - scores(confusion(labels, predictions[:, baseline_index, source_index]))[0],
                      saved[f"delta_{source}_macro_f1"])
            changes = transition(labels, predictions[:, baseline_index, 1], predictions[:, candidate_index, 1]).sum(axis=0)
            for index, key in enumerate(("changed_predictions", "new_errors", "corrected_errors")):
                close(changes[index], saved[key])
        classification.append((labels, predictions.reshape(len(ids), 6), val.lesion_id.to_numpy()))
        geometry_frames, geometry_reports = [], []
        for mode in MODES:
            geo_prefix = (f"reports/roi_geometry_sensitivity/d27_fold{fold}_geometry_variants" if mode == "ce"
                          else f"reports/roi_loss_geometry/d28_{mode}_fold{fold}")
            data = pd.read_csv(ROOT / f"{geo_prefix}.csv", dtype={"image_id": str, "lesion_id": str}).fillna("")
            require(data.eligible.isin([True, False]).all(), "Invalid eligibility values")
            data["variant_order"] = data.variant.map(dict(zip(VARIANTS, range(6))))
            require(data.variant_order.notna().all(), "Unexpected variant")
            data = data.sort_values(["image_id", "variant_order"]).reset_index(drop=True)
            require(not data.duplicated(["image_id", "variant"]).any() and
                    data.image_id.tolist() == np.repeat(ids, 6).tolist(), "Geometry coverage mismatch")
            require((data.fold == fold).all(), "Geometry fold mismatch")
            for column in ("lesion_id", "dx"):
                require(data[column].tolist() == np.repeat(val[column], 6).tolist(), "Geometry metadata mismatch")
            geo_report = read_json(f"{geo_prefix}.json")
            require(geo_report["fold"] == fold and geo_report["n_images"] == len(val) and
                    geo_report["n_rows"] == len(data) and
                    geo_report["exact_reference_predictions_reproduced"] == len(val), "Geometry replay gate mismatch")
            expected_hash = report["results"][mode]["checkpoint_sha256"]
            require(geo_report.get("checkpoint_sha256", geo_report.get("d22_checkpoint_sha256")) == expected_hash,
                    "Geometry checkpoint mismatch")
            if mode != "ce":
                require(geo_report["geometry_eligibility_verified"] and not geo_report["preflight"] and
                        geo_report["model"] == mode, "D28 geometry protocol mismatch")
            for extension in ("csv", "json"):
                record(f"{geo_prefix}.{extension}")
            geometry_frames.append(data)
            geometry_reports.append(geo_report)
        metadata_columns = [column for column in geometry_frames[0] if column not in {
            "reference_prediction", "variant_prediction", "outcome", "baseline_true_probability",
            "variant_true_probability", "baseline_top2_logit_margin", "variant_top2_logit_margin"}]
        for data in geometry_frames[1:]:
            pd.testing.assert_frame_equal(data[metadata_columns], geometry_frames[0][metadata_columns], check_dtype=False)
        gate_path = f"reports/roi_geometry_sensitivity/d27_fold{fold}_reference_replay.json"
        gate = read_json(gate_path)
        record(gate_path)
        require(gate["n_checked"] == len(val) and gate["exact_reference_prediction_matches"] == len(val)
                and gate["jpeg_byte_identical"] == len(val) and gate["D22_checkpoint_sha256"] ==
                report["results"]["ce"]["checkpoint_sha256"], "D27 stored replay gate mismatch")
        model_predictions = []
        for mode_index, (data, geo_report) in enumerate(zip(geometry_frames, geometry_reports)):
            variants, common = verify_geometry(data, geo_report, labels, predictions[:, mode_index, 0])
            model_predictions.append(np.column_stack((predictions[:, mode_index, 0], variants)))
        geo_predictions = np.stack(model_predictions, axis=1)
        geometry.append((labels[common], geo_predictions[common].astype(int).reshape(-1, 21),
                         val.lesion_id.to_numpy()[common]))
    return classification, geometry, verification, provenance


def cluster_features(labels, predictions, lesions, geometry=False):
    codes, unique = pd.factorize(lesions, sort=True)
    feature_count = predictions.shape[1] * 49
    extra = np.empty((len(labels), 0))
    if geometry:
        models = predictions.reshape(-1, 3, 7)
        extra = np.concatenate([transition(labels[:, None], models[:, model, :1], models[:, model, 1:])
                                .reshape(len(labels), -1) for model in range(3)], axis=1).astype(float)
    features = np.zeros((len(unique), feature_count + extra.shape[1]), dtype=float)
    for index in range(predictions.shape[1]):
        np.add.at(features, (codes, index * 49 + labels * 7 + predictions[:, index]), 1)
    if geometry:
        np.add.at(features[:, feature_count:], codes, extra)
    return features


def evaluate_features(features, prediction_count, geometry):
    matrices = features[..., :prediction_count * 49].reshape(*features.shape[:-1], prediction_count, 7, 7)
    values = scores(matrices)
    if geometry:
        values = values.reshape(*values.shape[:-2], 3, 7, 2)
        rates = features[..., prediction_count * 49:].reshape(*features.shape[:-1], 3, 6, 3)
        population = matrices[..., 0, :, :].sum(axis=(-2, -1))
        rates = rates / population[..., None, None, None]
        return values, rates
    return values.reshape(*values.shape[:-2], 3, 2, 2), None


def contrasts(fold_values, pooled_values, pooled_rates, geometry=False):
    result = {}
    for baseline, candidate in PAIRS:
        prefix = f"{MODES[candidate]}_minus_{MODES[baseline]}"
        for metric_index, metric in enumerate(("macro_f1", "accuracy")):
            if not geometry:
                for source_index, source in enumerate(SOURCES):
                    result[f"{prefix}/{source}/fold_mean_{metric}"] = (
                        fold_values[..., candidate, source_index, metric_index]
                        - fold_values[..., baseline, source_index, metric_index])
                    result[f"{prefix}/{source}/pooled_{metric}"] = (
                        pooled_values[..., candidate, source_index, metric_index]
                        - pooled_values[..., baseline, source_index, metric_index])
            else:
                for variant_index, variant in enumerate(("reference", *VARIANTS)):
                    for label, values in (("fold_mean", fold_values), ("pooled", pooled_values)):
                        difference = values[..., candidate, variant_index, metric_index] - values[..., baseline, variant_index, metric_index]
                        result[f"{prefix}/{variant}/{label}_{metric}"] = difference
                        if variant_index:
                            result[f"{prefix}/{variant}/{label}_sensitivity_delta_{metric}"] = difference - (
                                values[..., candidate, 0, metric_index] - values[..., baseline, 0, metric_index])
                result[f"{prefix}/six_variant_mean/fold_mean_{metric}"] = (
                    fold_values[..., candidate, 1:, metric_index].mean(axis=-1)
                    - fold_values[..., baseline, 1:, metric_index].mean(axis=-1))
        if geometry:
            for rate_index, rate in enumerate(("flip", "regression", "correction")):
                difference = pooled_rates[..., candidate, :, rate_index] - pooled_rates[..., baseline, :, rate_index]
                result[f"{prefix}/all_variants/{rate}_rate"] = difference.mean(axis=-1)
                for index, variant in enumerate(VARIANTS):
                    result[f"{prefix}/{variant}/{rate}_rate"] = difference[..., index]
    if geometry:
        for model_index, mode in enumerate(MODES):
            for index, variant in enumerate(VARIANTS, start=1):
                for label, values in (("fold_mean", fold_values), ("pooled", pooled_values)):
                    result[f"{mode}/{variant}/{label}_minus_reference_f1"] = (
                        values[..., model_index, index, 0] - values[..., model_index, 0, 0])
    return result


def bootstrap(folds, iterations, seed, geometry=False):
    rng = np.random.default_rng(seed)
    prediction_count = 21 if geometry else 6
    fold_features = [cluster_features(*fold, geometry=geometry) for fold in folds]
    point_features = np.stack([features.sum(axis=0) for features in fold_features])
    point_fold, _ = evaluate_features(point_features, prediction_count, geometry)
    point_pooled, point_rates = evaluate_features(point_features.sum(axis=0), prediction_count, geometry)
    point = contrasts(point_fold.mean(axis=0), point_pooled, point_rates, geometry)
    all_draws = []
    for fold_index, features in enumerate(fold_features):
        n_lesions = len(features)
        draws = np.empty((iterations, features.shape[1]))
        for start in range(0, iterations, 128):
            stop = min(start + 128, iterations)
            weights = rng.multinomial(n_lesions, np.full(n_lesions, 1 / n_lesions), size=stop - start)
            draws[start:stop] = weights @ features
        all_draws.append(draws)
        print(f"Bootstrap {'geometry' if geometry else 'classification'} fold {fold_index + 1}: {iterations}", flush=True)
    fold_draws = np.stack(all_draws, axis=1)
    fold_values, _ = evaluate_features(fold_draws, prediction_count, geometry)
    pooled_values, rates = evaluate_features(fold_draws.sum(axis=1), prediction_count, geometry)
    samples = contrasts(fold_values.mean(axis=1), pooled_values, rates, geometry)
    return {key: {"estimate": float(point[key]),
                  "percentile_95_ci": np.quantile(values, [0.025, 0.975], method="linear").tolist()}
            for key, values in samples.items()}


def summarize_classification(folds):
    labels = np.concatenate([fold[0] for fold in folds])
    predictions = np.concatenate([fold[1] for fold in folds]).reshape(-1, 3, 2)
    result = {}
    for mode_index, mode in enumerate(MODES):
        result[mode] = {}
        for source_index, source in enumerate(SOURCES):
            per_fold = [metrics(fold[0], fold[1].reshape(-1, 3, 2)[:, mode_index, source_index]) for fold in folds]
            result[mode][source] = {
                "per_fold": per_fold,
                "fold_summary": {key: mean_sd([item[key] for item in per_fold]) for key in ("macro_f1", "accuracy")},
                "pooled_oof": metrics(labels, predictions[:, mode_index, source_index]),
                "per_class_fold_summary": {
                    name: {key: mean_sd([item["per_class"][name][key] for item in per_fold])
                           for key in ("precision", "recall", "f1")}
                    for name in CLASS_ORDER},
            }
    return result


def classification_contrasts(folds):
    result = {}
    for baseline, candidate in PAIRS:
        name = f"{MODES[candidate]}_minus_{MODES[baseline]}"
        result[name] = {}
        for source_index, source in enumerate(SOURCES):
            differences, changes = [], []
            for labels, predictions, _ in folds:
                predictions = predictions.reshape(-1, 3, 2)
                base, new = predictions[:, baseline, source_index], predictions[:, candidate, source_index]
                differences.append(scores(confusion(labels, new)) - scores(confusion(labels, base)))
                changes.append(transition(labels, base, new).sum(axis=0))
            counts = np.sum(changes, axis=0)
            result[name][source] = {
                "per_fold_delta_f1": [float(item[0]) for item in differences],
                "per_fold_delta_accuracy": [float(item[1]) for item in differences],
                "delta_macro_f1": mean_sd([item[0] for item in differences]),
                "delta_accuracy": mean_sd([item[1] for item in differences]),
                "changed_predictions": int(counts[0]), "new_errors": int(counts[1]),
                "corrected_errors": int(counts[2]),
            }
    return result


def summarize_geometry(folds, classification):
    labels = np.concatenate([fold[0] for fold in folds])
    predictions = np.concatenate([fold[1] for fold in folds]).reshape(-1, 3, 7)
    total_labels = np.concatenate([fold[0] for fold in classification])
    result = {"common_images": len(labels), "common_lesions": sum(len(set(fold[2])) for fold in folds),
              "opportunities_per_model": len(labels) * 6,
              "class_coverage": {name: {"eligible_images": int((labels == index).sum()),
                                        "all_images": int((total_labels == index).sum()),
                                        "coverage": float((labels == index).sum() / (total_labels == index).sum())}
                                 for index, name in enumerate(CLASS_ORDER)}, "models": {}}
    for mode_index, mode in enumerate(MODES):
        baseline = predictions[:, mode_index, 0]
        changes = transition(labels[:, None], baseline[:, None], predictions[:, mode_index, 1:])
        counts = changes.sum(axis=(0, 1))
        reference_correct = int((baseline == labels).sum()) * 6
        variants = {}
        for variant_index, variant in enumerate(VARIANTS, start=1):
            differences = [scores(confusion(fold[0], fold[1].reshape(-1, 3, 7)[:, mode_index, variant_index]))[0]
                           - scores(confusion(fold[0], fold[1].reshape(-1, 3, 7)[:, mode_index, 0]))[0] for fold in folds]
            variants[variant] = {
                "pooled": metrics(labels, predictions[:, mode_index, variant_index]),
                "fold_delta_f1": differences, "fold_delta_f1_summary": mean_sd(differences),
                "pooled_delta_f1": float(scores(confusion(labels, predictions[:, mode_index, variant_index]))[0]
                                          - scores(confusion(labels, baseline))[0]),
            }
        result["models"][mode] = {
            "reference": metrics(labels, baseline), "variants": variants,
            "flips": int(counts[0]), "regressions": int(counts[1]), "corrections": int(counts[2]),
            "flip_rate": float(counts[0] / changes.shape[0] / 6),
            "regression_rate": float(counts[1] / changes.shape[0] / 6),
            "correction_rate": float(counts[2] / changes.shape[0] / 6),
            "regression_given_reference_correct": float(counts[1] / reference_correct),
            "correction_given_reference_wrong": float(counts[2] / (len(labels) * 6 - reference_correct)),
            "any_flip_images": int(changes[:, :, 0].any(axis=1).sum()),
            "class_rates": {name: {"opportunities": int((labels == index).sum()) * 6,
                                   "flip_rate": float(changes[labels == index, :, 0].mean()),
                                   "regression_rate": float(changes[labels == index, :, 1].mean()),
                                   "correction_rate": float(changes[labels == index, :, 2].mean())}
                            for index, name in enumerate(CLASS_ORDER)},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=Path("reports/roi_loss/d28_aggregate.json"))
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    require(output.is_relative_to(ROOT / "reports") and output.suffix == ".json", "Output must be repository reports JSON")
    require(args.iterations >= 2, "At least two bootstrap iterations required")
    if output.exists():
        raise FileExistsError("Aggregation output already exists; choose a new --output")
    classification, geometry, verification, provenance = load_evidence()
    report = {
        "experiment": "D28 ROI loss closeout", "class_order": list(CLASS_ORDER),
        "classification": summarize_classification(classification),
        "classification_contrasts": classification_contrasts(classification),
        "geometry": summarize_geometry(geometry, classification), "verification": verification,
        "bootstrap": {"iterations": args.iterations, "seed": args.seed,
                      "classification": bootstrap(classification, args.iterations, args.seed),
                      "geometry": bootstrap(geometry, args.iterations, args.seed, geometry=True)},
        "methods": {
            "metrics": "Seven fixed classes, zero_division=0; unweighted macro F1; accuracy per image. Fold means equally weight five folds; SD uses ddof=1. Pooled OOF recomputes metrics from pooled confusion counts.",
            "pairing": "All three candidate-minus-baseline contrasts: scaled_ce-ce, ldam-ce, ldam-scaled_ce. Reference and predicted classification use all 8530 canonical images. Geometry uses identical six-way eligible image IDs across all models; CE rows are archived D27, not a new inference run.",
            "bootstrap": "Reset NumPy default_rng(seed) separately for classification and geometry. Process folds 1..5; images sorted by image_id, lesion IDs factorized sorted within each fold. Draw the original number of lesions uniformly with replacement within each fixed fold using multinomial counts in batches of 128. Retain all images and all model/variant predictions of each sampled lesion with multiplicity. Geometry samples eligible lesions and retains their common-eligible images. All contrasts share draws within each analysis. Recompute fold and pooled confusion matrices. Percentile 95% intervals use linear 0.025/0.975 quantiles, no multiplicity adjustment.",
            "geometry": "Six controlled reference-crop perturbations. Common eligibility is intersection of six variants, identically checked against D27 for all models. Flip includes wrong-to-wrong. Unconditional flip/regression/correction rates divide by images*6; conditional regression divides by reference-correct opportunities, correction by reference-wrong opportunities. Matched F1 differences compare each variant with the same model reference on identical support; cross-model sensitivity_delta subtracts those within-model differences. Six-variant mean averages six F1 metrics, never treats perturbations as independent images.",
            "verification": "Frozen split SHA256 and live metadata; zero lesion overlap; canonical IDs and labels; all new epoch reports reconcile to histories/best summaries; actual checkpoint bytes match saved hashes; CE matches archived D22 hashes and D23 row predictions; geometry rectangles, eligibility and exclusions equal archived D27; stored exact reference replay gates reconcile. No new inference or pixel reconstruction.",
        },
        "limitations": [
            "Selected-checkpoint development evidence only; no independent or clinical validation.",
            "Bootstrap conditions on fixed trained checkpoints and folds; it excludes training/selection uncertainty and dependence from overlapping training sets.",
            "Exploratory multiple comparisons; percentile intervals are not adjusted and may be unstable for rare classes. Fixed seven-class F1 assigns zero to absent classes.",
            "Geometry eligibility selects 4205 images; minority-class coverage differs. Artificial reference-mask perturbations differ from predicted-mask errors. Confidence and raw logit margins across losses are not calibrated comparisons.",
            "Current source hashes document inspected bytes, not proof of exact historical training source. New-model reference replay is reconciled from saved row evidence and recorded exact geometry gates, without repeating inference.",
            "Historical source/report files are preserved; provenance hashes refer to current working-tree bytes and may change under Git newline normalization. Checkpoint hashes refer to unchanged binary bytes.",
        ],
        "input_sha256": dict(sorted(provenance.items())),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {output.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
