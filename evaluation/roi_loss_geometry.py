from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from evaluation.compare_roi_loss import (
    config as loss_config,
)

from evaluation.roi_geometry_sensitivity import (
    ROOT,
    CLASSES,
    GEOMETRY_VARIANTS,
    VARIANT_FIELDNAMES,
    fingerprint,
    jpeg_bytes,
    variant_boxes,
    summarize_geometry_rows,
    verify_replay_gate,
    choose_smoke_cases,
)

from evaluation.roi_geometry_sensitivity import (
    preflight as d27_preflight,
)

MODES = ("ce", "scaled_ce", "ldam")

def prepare_fold(args, mode, destination):
    checked = d27_preflight(args.fold, destination)

    val, historical, masks, members, ce_checkpoint, _ = checked

    verify_replay_gate(args.fold, val, ce_checkpoint)

    paths = loss_config(args)
    checkpoint = paths[mode]["checkpoint"]

    prefix = paths["output_prefix"]
    report = json.loads(
        prefix.with_suffix(".json").read_text(encoding="utf-8")
    )

    if (
        report["fold"] != args.fold
        or report["preflight"] != args.preflight
        or report["n_validation"] != len(val)
        or report["class_order"] != list(CLASSES)
    ):
        raise ValueError("D28 evaluation report mismatch")

    if fingerprint(checkpoint) != report["results"][mode]["checkpoint_sha256"]:
        raise ValueError(f"{mode}: checkpoint fingerprint mismatch")

    predictions = pd.read_csv(
        prefix.with_suffix(".csv"), dtype=str
    )

    if (
        not predictions.image_id.is_unique
        or set(predictions.image_id) != set(val.image_id)
    ):
        raise ValueError("Validation image IDs mismatch")

    expected = predictions.set_index("image_id")

    for row in val.itertuples(index=False):
        saved = expected.loc[row.image_id]

        if (
            saved.dx != row.dx
            or saved.true_label != row.dx
            or saved.lesion_id != str(row.lesion_id)
        ):
            raise ValueError(f"Metadata mismatch: {row.image_id}")

    expected["reference_prediction"] = (
        expected[f"{mode}_reference"].map(CLASSES.index)
    )

    if mode == "ce":
        for image_id in val.image_id:
            if (
                expected.loc[image_id, "reference_prediction"]
                != int(historical.loc[image_id, "reference_prediction"])
            ):
                raise ValueError(f"Historical CE mismatch: {image_id}")

    return val, expected, masks, members, checkpoint, report

def geometry_full_fold(fold, checked, device_name, mode):
    """Re-evaluate original reference crops and six controlled geometry variants.

    No reports are written until all checks, inference and aggregation succeed.
    The caller writes CSV + JSON exclusively to new paths.
    """
    import torch
    from PIL import Image
    from torchvision.models import ConvNeXt_Tiny_Weights
    from evaluation.compare_predicted_roi import build_model, select_device
    from evaluation.roi_geometry_diagnostics import geometry
    from preprocessing.roi_crop import crop_lesion_with_margin

    val, expected_by_id, masks_by_id, mask_members, checkpoint, _ = checked
    device = select_device(device_name)
    model = build_model(checkpoint, device)
    transform = ConvNeXt_Tiny_Weights.DEFAULT.transforms()
    rows, baseline_scores, pending, jobs = [], {}, [], []
    roi_status = Counter()
    replayed = 0

    def queue(kind, row_idx, image_id, true_idx, crop):
        with Image.open(BytesIO(jpeg_bytes(crop))) as encoded:
            tensor = transform(encoded.convert("RGB"))
        pending.append(tensor)
        jobs.append((kind, row_idx, image_id, true_idx))
        if len(pending) >= 8:
            flush()

    def flush():
        nonlocal replayed
        if not pending:
            return
        with torch.inference_mode():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(torch.stack(pending).to(device))
            probabilities = logits.float().softmax(1).cpu()
            values = logits.float().topk(2, dim=1).values.cpu()
            predictions = logits.argmax(1).cpu().tolist()
        for k, (kind, row_idx, image_id, true_idx) in enumerate(jobs):
            prediction = int(predictions[k])
            confidence = float(probabilities[k, true_idx].item())
            margin = float((values[k, 0] - values[k, 1]).item())
            expected = int(expected_by_id.loc[image_id, "reference_prediction"])
            if kind == "baseline":
                if prediction != expected:
                    raise ValueError(
                        f"{mode}: replay mismatch before geometry analysis: {image_id}"
                    )
                baseline_scores[image_id] = (confidence, margin)
                replayed += 1
            else:
                rec = rows[row_idx]
                rec["variant_prediction"] = prediction
                rec["variant_true_probability"] = confidence
                rec["variant_top2_logit_margin"] = margin
                rec["outcome"] = (
                    "unchanged" if prediction == expected else
                    "regression" if expected == true_idx else
                    "correction" if prediction == true_idx else
                    "wrong_to_other_wrong"
                )
        pending.clear()
        jobs.clear()

    with ZipFile(ROOT / "Masks.zip") as archive:
        for n, row in enumerate(val.itertuples(index=False), start=1):
            with Image.open(ROOT / f"data/images/{row.image_id}.jpg") as original:
                image = original.convert("RGB")
            with Image.open(BytesIO(archive.read(
                    mask_members[Path(masks_by_id[row.image_id]).name]))) as original_mask:
                mask = original_mask.convert("L")
            if image.size != mask.size:
                raise ValueError(f"Image/mask size mismatch: {row.image_id}")
            g = geometry(mask)
            baseline_crop, status = crop_lesion_with_margin(image, mask, margin=0.15)
            if (status != g["status"]
                    or baseline_crop.size != (g["crop_width"], g["crop_height"])):
                raise ValueError(f"ROI geometry mismatch: {row.image_id}")
            roi_status[status] += 1
            reference_path = ROOT / (
                f"data/processed_roi_margin15_v1/{row.source_split}/{row.dx}/"
                f"{row.image_id}_224x224.jpg"
            )
            if jpeg_bytes(baseline_crop) != reference_path.read_bytes():
                raise ValueError(f"Reference JPEG bytes mismatch: {row.image_id}")
            true_idx = CLASSES.index(row.dx)
            reference_pred = int(expected_by_id.loc[row.image_id, "reference_prediction"])
            queue("baseline", None, row.image_id, true_idx, baseline_crop)
            baseline_box = (
                g["crop_left"], g["crop_top"], g["crop_right"], g["crop_bottom"]
            )
            available = (variant_boxes(baseline_box, image.size, mask)
                         if status == "roi" else {})
            if status == "roi" and jpeg_bytes(image.crop(baseline_box)) != reference_path.read_bytes():
                raise ValueError(f"Reference geometry rectangle mismatch: {row.image_id}")
            for variant in GEOMETRY_VARIANTS:
                box, reason = available[variant] if status == "roi" else (None, "reference_fallback")
                rec = {
                    "fold": fold, "image_id": row.image_id, "lesion_id": row.lesion_id,
                    "dx": row.dx, "true_label": true_idx,
                    "reference_prediction": reference_pred,
                    "reference_status": status,
                    "variant": variant,
                    "eligible": box is not None,
                    "exclusion_reason": reason,
                    "baseline_crop_fraction": g["crop_fraction"],
                    "variant_crop_fraction": ((box[2] - box[0]) * (box[3] - box[1])
                                             / (image.width * image.height)) if box else None,
                    "baseline_crop_left": baseline_box[0],
                    "baseline_crop_top": baseline_box[1],
                    "baseline_crop_right": baseline_box[2],
                    "baseline_crop_bottom": baseline_box[3],
                    "variant_crop_left": box[0] if box else None,
                    "variant_crop_top": box[1] if box else None,
                    "variant_crop_right": box[2] if box else None,
                    "variant_crop_bottom": box[3] if box else None,
                    "variant_prediction": None,
                    "outcome": "excluded" if box is None else None,
                    "baseline_true_probability": None,
                    "variant_true_probability": None,
                    "baseline_top2_logit_margin": None,
                    "variant_top2_logit_margin": None,
                }
                row_idx = len(rows)
                rows.append(rec)
                if box is not None:
                    queue("variant", row_idx, row.image_id, true_idx, image.crop(box))
            if n % 250 == 0 or n == len(val):
                print(f"Fold {fold}: geometry checked {n}/{len(val)} images")
        flush()

    if replayed != len(val) or len(baseline_scores) != len(val):
        raise ValueError("Incomplete baseline predictions in geometry full fold")
    if len(rows) != len(val) * len(GEOMETRY_VARIANTS):
        raise ValueError("Unexpected number of geometry records")
    for rec in rows:
        score, margin = baseline_scores[rec["image_id"]]
        rec["baseline_true_probability"] = score
        rec["baseline_top2_logit_margin"] = margin
        if rec["eligible"] and (rec["variant_prediction"] is None or rec["outcome"] is None):
            raise ValueError(f"Missing variant prediction for {rec['image_id']}")
        if not rec["eligible"] and rec["variant_prediction"] is not None:
            raise ValueError("Excluded geometry case unexpectedly has a prediction")
    report = summarize_geometry_rows(
        rows, fold, fingerprint(checkpoint), len(val), roi_status, device.type)
    report["exact_reference_predictions_reproduced"] = replayed
    report["experiment"] = "D28 ROI loss geometry robustness"
    report["model"] = mode
    report["checkpoint"] = checkpoint.relative_to(ROOT).as_posix()
    report["checkpoint_sha256"] = report.pop("d22_checkpoint_sha256")
    report["preflight"] = checked[-1]["preflight"]

    report["fixed_parameters"]["training"] = (
        f"Frozen {mode} classifier; no training during evaluation"
    )

    report["limitations"].append(
        "Raw logit margins and probabilities are not directly "
        "comparable across different training loss configurations."
    )
    return rows, report

def verify_geometry_eligibility(fold, rows):
    historical_path = ROOT / (
        f"reports/roi_geometry_sensitivity/"
        f"d27_fold{fold}_geometry_variants.csv"
    )

    historical = pd.read_csv(
        historical_path,
        dtype={"image_id": str, "lesion_id": str}
    )

    actual = pd.DataFrame(rows)
    actual["lesion_id"] = actual["lesion_id"].astype(str)

    columns = [
        "fold", "image_id", "lesion_id", "dx",
        "true_label", "variant", "eligible",
        "reference_status", "exclusion_reason",
        "baseline_crop_left", "baseline_crop_top",
        "baseline_crop_right", "baseline_crop_bottom",
        "variant_crop_left", "variant_crop_top",
        "variant_crop_right", "variant_crop_bottom",
    ]

    historical = historical[
        historical["image_id"].isin(actual["image_id"])
    ]

    def normalize(frame):
        frame = frame[columns].copy()
        frame["exclusion_reason"] = (
            frame["exclusion_reason"].fillna("")
        )
        return frame.sort_values(
            ["image_id", "variant"]
        ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        normalize(actual),
        normalize(historical),
        check_dtype=False,
        check_exact=True,
    )

    print("Geometry eligibility verification: PASS")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold", type=int,
        choices=range(1, 6), required=True
    )
    parser.add_argument(
        "--model", choices=MODES, required=True
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto"
    )
    parser.add_argument("--preflight", action="store_true")

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--smoke-test", action="store_true")
    action.add_argument("--run", action="store_true")

    args = parser.parse_args()

    suffix = "_preflight" if args.preflight else ""

    destination = ROOT / (
        f"reports/roi_loss_geometry/"
        f"d28_{args.model}_fold{args.fold}{suffix}.csv"
    )

    summary_path = destination.with_suffix(".json")

    if destination.exists() or summary_path.exists():
        raise FileExistsError("Geometry output already exists")

    checked = prepare_fold(args, args.model, destination)

    if args.dry_run:
        print("Preflight verification: PASS")
        return

    if args.smoke_test:
        val = checked[0]
        selected = choose_smoke_cases(val)
        ids = {row.image_id for row in selected}

        val = val[val.image_id.isin(ids)].copy()
        checked = (val, *checked[1:])

    rows, report = geometry_full_fold(
        args.fold, checked, args.device, args.model
    )

    verify_geometry_eligibility(args.fold, rows)
    report["geometry_eligibility_verified"] = True

    if args.smoke_test:
        print("Geometry smoke test: PASS")
        print("Checked images:", report["n_images"])
        print("No files created.")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open(
        "x", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=VARIANT_FIELDNAMES
        )
        writer.writeheader()
        writer.writerows(rows)

    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Geometry evaluation: PASS")
    print("Saved:", destination, summary_path)


if __name__ == "__main__":
    main()