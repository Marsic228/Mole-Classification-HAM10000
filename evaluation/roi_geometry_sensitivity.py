"""D27 stage 1: strict reference-ROI replay, without model training or crop exports.

Copy this new file to evaluation/roi_geometry_sensitivity.py in the HAM10000 repo.
Run from repository root:
    python -m evaluation.roi_geometry_sensitivity --fold 1 --dry-run
    python -m evaluation.roi_geometry_sensitivity --fold 1 --smoke-test
    python -m evaluation.roi_geometry_sensitivity --fold 1 --run
    python -m evaluation.roi_geometry_sensitivity --fold 1 --geometry-smoke-test
    python -m evaluation.roi_geometry_sensitivity --fold 1 --geometry-run
    python -m evaluation.roi_geometry_sensitivity --fold 1 --geometry-smoke-test

--smoke-test replays up to two images per class; --run replays the entire
held-out fold. No existing crops, checkpoints, or historical reports are edited.
--run writes a new replay JSON. --geometry-run writes new per-variant CSV/JSON
reports after all inference and validation succeeds.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import chdir
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
RUN = "convnext_tiny_natural_ce_roi_margin15_seed123"  # D22, NOT D26 control
ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path: Path) -> str:
    h = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_archived_input_fingerprints() -> None:
    """Keep mask provenance fixed to the previously audited D22/D23 inputs."""
    manifest_file = ROOT / "reports/segmentation/phase1_artifact_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    known = {a["path"]: a for a in manifest["artifacts"]}
    for name in ("Masks.zip", "Masks_to_IsicId_mapping.csv"):
        record = known.get(name)
        source = ROOT / name
        if not record or not source.is_file():
            raise FileNotFoundError(f"Missing source/manifest fingerprint for {name}")
        if source.stat().st_size != record["size_bytes"] or fingerprint(source) != record["sha256"]:
            raise ValueError(f"Historical source fingerprint mismatch: {name}")


def make_archive_index(archive: ZipFile) -> dict[str, str]:
    by_name = {}
    for member in archive.namelist():
        if not member.lower().endswith(".png"):
            continue
        name = Path(member).name
        if name in by_name:
            raise ValueError(f"Ambiguous PNG basename in Masks.zip: {name}")
        by_name[name] = member
    return by_name


def jpeg_bytes(crop) -> bytes:
    """Mirror crop.resize((224,224)).save('...jpg') in roi_crop.export_roi_dataset."""
    out = BytesIO()
    crop.resize((224, 224)).save(out, format="JPEG")
    return out.getvalue()


def same_decoded_rgb(generated: bytes, archived: bytes) -> bool:
    """Byte identity is preferred; pixel identity is sufficient for model input."""
    if generated == archived:
        return True
    from PIL import Image, ImageChops
    with Image.open(BytesIO(generated)) as a, Image.open(BytesIO(archived)) as b:
        aa = a.convert("RGB")
        bb = b.convert("RGB")
    return aa.size == bb.size and ImageChops.difference(aa, bb).getbbox() is None


def preflight(fold: int, destination: Path):
    import pandas as pd
    from core.canonical_cv import get_fold_metadata
    from evaluation.compare_predicted_roi import verify_checkpoint

    if not destination.is_relative_to(ROOT / "reports"):
        raise ValueError("Output must be inside reports/ in the repository")
    if destination.exists():
        raise FileExistsError(f"Output exists; refusing overwrite: {destination.relative_to(ROOT)}")
    if not (ROOT / "data/images").is_dir():
        raise FileNotFoundError("data/images is missing")
    if not (ROOT / "data/processed_roi_margin15_v1").is_dir():
        raise FileNotFoundError("Existing reference-ROI JPEG directory is missing")

    with chdir(ROOT):
        _, val = get_fold_metadata(fold)
    val = val.reset_index(drop=True)
    if not val.image_id.is_unique or not set(val.dx).issubset(CLASSES):
        raise ValueError("Invalid canonical validation IDs/classes")
    if len(val) not in (1705, 1706, 1707):
        raise ValueError("Unexpected validation fold size")

    checkpoint = ROOT / f"checkpoints/{RUN}_fold{fold}_best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing D22 checkpoint for Fold {fold}")
    verify_checkpoint(checkpoint, fold)  # size and SHA-256 from archived manifest
    check_archived_input_fingerprints()

    saved_predictions = ROOT / (
        f"reports/segmentation/small_unet_fold{fold}_seed123/"
        f"classifier_predicted_vs_reference_fold{fold}.csv"
    )
    if not saved_predictions.is_file():
        raise FileNotFoundError(f"Missing historical per-image predictions: Fold {fold}")
    pred = pd.read_csv(saved_predictions, dtype={"image_id": str, "dx": str})
    expected_columns = {
        "image_id", "dx", "true_label", "reference_prediction", "predicted_mask_prediction"
    }
    if not expected_columns.issubset(pred.columns) or not pred.image_id.is_unique:
        raise ValueError("Invalid saved D23 prediction CSV")
    if set(pred.image_id) != set(val.image_id) or len(pred) != len(val):
        raise ValueError("Saved D23 predictions do not match canonical image IDs")
    expected_by_id = pred.set_index("image_id")
    for row in val.itertuples(index=False):
        saved = expected_by_id.loc[row.image_id]
        if saved.dx != row.dx or int(saved.true_label) != CLASSES.index(row.dx):
            raise ValueError(f"Saved diagnosis/label mismatch: {row.image_id}")

    mapping_file = ROOT / "Masks_to_IsicId_mapping.csv"
    mapping_df = pd.read_csv(mapping_file, dtype={"ISIC_ID": str, "Filename": str})
    if not {"ISIC_ID", "Filename"}.issubset(mapping_df.columns):
        raise ValueError("Mask mapping lacks ISIC_ID or Filename")
    if mapping_df.ISIC_ID.isna().any() or mapping_df.ISIC_ID.duplicated().any():
        raise ValueError("Mask mapping has null or duplicate ISIC_ID values")
    masks_by_id = mapping_df.set_index("ISIC_ID")["Filename"].to_dict()
    with ZipFile(ROOT / "Masks.zip") as archive:
        mask_members = make_archive_index(archive)

    for row in val.itertuples(index=False):
        img = ROOT / f"data/images/{row.image_id}.jpg"
        roi = ROOT / (
            f"data/processed_roi_margin15_v1/{row.source_split}/{row.dx}/"
            f"{row.image_id}_224x224.jpg"
        )
        if not img.is_file() or not roi.is_file():
            raise FileNotFoundError(f"Missing original or archived ROI input: {row.image_id}")
        if row.image_id not in masks_by_id:
            raise ValueError(f"Missing reference mask mapping: {row.image_id}")
        basename = Path(masks_by_id[row.image_id]).name
        if basename not in mask_members:
            raise FileNotFoundError(f"Reference mask missing in Masks.zip: {row.image_id}")

    reference_report_path = ROOT / f"reports/{RUN}_fold{fold}_evaluation.json"
    if not reference_report_path.is_file():
        raise FileNotFoundError(f"Missing D22 fold evaluation JSON: {fold}")
    reference_report = json.loads(reference_report_path.read_text(encoding="utf-8"))
    if (int(reference_report["fold"]) != fold
            or reference_report["class_names"] != list(CLASSES)
            or int(reference_report["total_checked"]) != len(val)):
        raise ValueError("D22 reference report labels/fold/count mismatch")

    return val, expected_by_id, masks_by_id, mask_members, checkpoint, reference_report


def choose_smoke_cases(val):
    """Deterministic 2 images from each class, in original validation order."""
    picked, count = [], Counter()
    for row in val.itertuples(index=False):
        if count[row.dx] < 2:
            picked.append(row)
            count[row.dx] += 1
    if any(count[c] < 2 for c in CLASSES):
        raise ValueError("Insufficient class coverage for smoke test")
    return picked


def replay(fold: int, checked, smoke: bool, device_name: str):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models import ConvNeXt_Tiny_Weights
    from evaluation.compare_predicted_roi import build_model, select_device
    from preprocessing.roi_crop import crop_lesion_with_margin

    val, expected_by_id, masks_by_id, mask_members, checkpoint, reference_report = checked
    selected = choose_smoke_cases(val) if smoke else list(val.itertuples(index=False))
    device = select_device(device_name)
    transform = ConvNeXt_Tiny_Weights.DEFAULT.transforms()
    model = build_model(checkpoint, device)
    status_counts = Counter()
    byte_equal = 0
    pixel_equal_only = 0
    correct_replay = 0
    predicted_labels = []
    true_labels = []
    pending = []
    pending_ids = []

    def flush():
        nonlocal correct_replay
        if not pending:
            return
        with torch.inference_mode():
            batch = torch.stack(pending).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(batch)
            result = logits.argmax(1).cpu().tolist()
        for image_id, prediction in zip(pending_ids, result):
            archived = int(expected_by_id.loc[image_id, "reference_prediction"])
            if int(prediction) != archived:
                raise ValueError(
                    f"Exact prediction replay FAILED for {image_id}: "
                    f"replayed={prediction}, D23 reference={archived}. "
                    "Stop: diagnose checkpoint/environment/transforms before geometry tests."
                )
            correct_replay += 1
            predicted_labels.append(int(prediction))
        pending.clear()
        pending_ids.clear()

    with ZipFile(ROOT / "Masks.zip") as archive:
        for idx, row in enumerate(selected, start=1):
            img_path = ROOT / f"data/images/{row.image_id}.jpg"
            with Image.open(img_path) as src:
                original = src.convert("RGB")
            member = mask_members[Path(masks_by_id[row.image_id]).name]
            with Image.open(BytesIO(archive.read(member))) as src_mask:
                mask = src_mask.convert("L")
            if original.size != mask.size:
                raise ValueError(f"Image-mask size mismatch: {row.image_id}")
            crop, status = crop_lesion_with_margin(original, mask, margin=0.15)
            status_counts[status] += 1
            generated = jpeg_bytes(crop)
            saved_path = ROOT / (
                f"data/processed_roi_margin15_v1/{row.source_split}/{row.dx}/"
                f"{row.image_id}_224x224.jpg"
            )
            saved_bytes = saved_path.read_bytes()
            if saved_bytes == generated:
                byte_equal += 1
            elif same_decoded_rgb(generated, saved_bytes):
                pixel_equal_only += 1
            else:
                raise ValueError(
                    f"Reference JPEG reconstruction FAILED for {row.image_id}: "
                    "decoded RGB pixels differ from archived D22 reference crop. "
                    "Stop before testing geometry."
                )
            with Image.open(BytesIO(generated)) as decoded:
                pending.append(transform(decoded.convert("RGB")))
            pending_ids.append(row.image_id)
            true_labels.append(CLASSES.index(row.dx))
            if len(pending) == 8:
                flush()
            if idx % 250 == 0 or idx == len(selected):
                print(f"Fold {fold}: reconstructed {idx}/{len(selected)} images")
        flush()

    from sklearn.metrics import f1_score
    macro = float(f1_score(true_labels, predicted_labels, labels=list(range(7)),
                           average="macro", zero_division=0))
    if not smoke and abs(macro - float(reference_report["macro_f1"])) > 0.003:
        raise ValueError("Replayed macro F1 disagrees with archived D22 reference report")

    report = {
        "experiment": "D27 reference-ROI reconstruction/replay gate",
        "stage": "smoke-test" if smoke else "full-fold-baseline-replay",
        "fold": fold,
        "n_checked": len(selected),
        "exact_reference_prediction_matches": correct_replay,
        "jpeg_byte_identical": byte_equal,
        "jpeg_pixel_identical_but_bytes_differ": pixel_equal_only,
        "crop_status_counts": dict(status_counts),
        "replayed_macro_f1": macro,
        "archive_macro_f1": float(reference_report["macro_f1"]),
        "D22_checkpoint_path": checkpoint.relative_to(ROOT).as_posix(),
        "D22_checkpoint_sha256": fingerprint(checkpoint),
        "reference_input": "Masks.zip + Masks_to_IsicId_mapping.csv + original JPEGs",
        "processing": "crop_lesion_with_margin(0.15), RGB resize(224x224), default JPEG, ConvNeXt_Tiny_Weights.DEFAULT.transforms()",
        "device_type": device.type,
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "pillow": __import__("PIL").__version__},
        "limitations": "Historical development fold replay only; not independent test data.",
    }
    return report


GEOMETRY_VARIANTS = ("left", "right", "up", "down", "scale_0p9", "scale_1p1")


def variant_boxes(base_box, size, mask):
    """Make six single-factor crop variants without clipping or moving the lesion.

    Returns {variant: (box, invalid_reason)}. Invalid crops are excluded, never
    silently clamped, padded or substituted by the baseline crop.
    """
    import numpy as np

    width, height = size
    l, t, r, b = base_box
    if not (0 <= l < r <= width and 0 <= t < b <= height):
        raise ValueError("Invalid baseline rectangle")
    fg = np.asarray(mask.convert("L")) > 127
    if fg.shape != (height, width):
        raise ValueError("Image and reference mask sizes differ")
    fg_count = int(np.count_nonzero(fg))
    if fg_count == 0 or int(np.count_nonzero(fg[t:b, l:r])) != fg_count:
        raise ValueError("Baseline ROI does not retain all reference-mask pixels")

    cw, ch = r - l, b - t
    shift_x, shift_y = round(0.05 * cw), round(0.05 * ch)
    proposed = {
        "left": (l - shift_x, t, r - shift_x, b),
        "right": (l + shift_x, t, r + shift_x, b),
        "up": (l, t - shift_y, r, b - shift_y),
        "down": (l, t + shift_y, r, b + shift_y),
    }
    for name, factor in (("scale_0p9", 0.9), ("scale_1p1", 1.1)):
        nw, nh = max(1, round(cw * factor)), max(1, round(ch * factor))
        x0 = round((l + r - nw) / 2)
        y0 = round((t + b - nh) / 2)
        proposed[name] = (x0, y0, x0 + nw, y0 + nh)

    checked = {}
    for name, (x0, y0, x1, y1) in proposed.items():
        box = (x0, y0, x1, y1)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            checked[name] = (None, "outside_image")
        elif int(np.count_nonzero(fg[y0:y1, x0:x1])) != fg_count:
            checked[name] = (None, "lesion_pixel_loss")
        else:
            checked[name] = (box, None)
    return checked


def geometry_smoke_test(fold, checked, device_name):
    """Small D27 geometry test; no report writes and no U-Net/training."""
    import torch
    from PIL import Image
    from torchvision.models import ConvNeXt_Tiny_Weights
    from evaluation.compare_predicted_roi import build_model, select_device
    from evaluation.roi_geometry_diagnostics import geometry
    from preprocessing.roi_crop import crop_lesion_with_margin

    val, expected_by_id, masks_by_id, mask_members, checkpoint, _ = checked
    gate_file = ROOT / f"reports/roi_geometry_sensitivity/d27_fold{fold}_reference_replay.json"
    if not gate_file.is_file():
        raise FileNotFoundError("Run the full baseline replay first")
    gate = json.loads(gate_file.read_text(encoding="utf-8"))
    if (gate.get("stage") != "full-fold-baseline-replay" or gate.get("fold") != fold
            or gate.get("n_checked") != len(val)
            or gate.get("exact_reference_prediction_matches") != len(val)
            or gate.get("jpeg_byte_identical") != len(val)
            or gate.get("D22_checkpoint_sha256") != fingerprint(checkpoint)):
        raise ValueError("The saved Fold baseline gate is missing or inconsistent")

    selected = choose_smoke_cases(val)
    device = select_device(device_name)
    model = build_model(checkpoint, device)
    transform = ConvNeXt_Tiny_Weights.DEFAULT.transforms()
    requested = Counter()
    excluded = Counter()
    outcomes = Counter()
    roi_status = Counter()
    per_variant = {name: Counter() for name in GEOMETRY_VARIANTS}
    pending, metadata = [], []

    def flush():
        if not pending:
            return
        with torch.inference_mode():
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                predictions = model(torch.stack(pending).to(device)).argmax(1).cpu().tolist()
        for (image_id, name, reference_pred, correct_idx), pred in zip(metadata, predictions):
            if name == "baseline":
                if pred != reference_pred:
                    raise ValueError(f"Baseline prediction mismatch for {image_id}")
                outcomes["baseline_replayed"] += 1
                continue
            per_variant[name]["evaluated"] += 1
            if pred != reference_pred:
                per_variant[name]["prediction_changed"] += 1
                outcomes["prediction_changed"] += 1
                if reference_pred == correct_idx:
                    per_variant[name]["regression"] += 1
                    outcomes["regression"] += 1
                elif pred == correct_idx:
                    per_variant[name]["correction"] += 1
                    outcomes["correction"] += 1
                else:
                    per_variant[name]["wrong_to_other_wrong"] += 1
        pending.clear()
        metadata.clear()

    with ZipFile(ROOT / "Masks.zip") as archive:
        for row in selected:
            with Image.open(ROOT / f"data/images/{row.image_id}.jpg") as src:
                image = src.convert("RGB")
            member = mask_members[Path(masks_by_id[row.image_id]).name]
            with Image.open(BytesIO(archive.read(member))) as src_mask:
                mask = src_mask.convert("L")
            g = geometry(mask)
            crop, status = crop_lesion_with_margin(image, mask, margin=0.15)
            if status != g["status"] or crop.size != (g["crop_width"], g["crop_height"]):
                raise ValueError(f"Reference geometry mismatch: {row.image_id}")
            roi_status[status] += 1
            saved_path = ROOT / (
                f"data/processed_roi_margin15_v1/{row.source_split}/{row.dx}/"
                f"{row.image_id}_224x224.jpg"
            )
            if jpeg_bytes(crop) != saved_path.read_bytes():
                raise ValueError(f"Reference JPEG bytes differ: {row.image_id}")
            reference_pred = int(expected_by_id.loc[row.image_id, "reference_prediction"])
            correct_idx = CLASSES.index(row.dx)

            def queue(name, input_crop):
                with Image.open(BytesIO(jpeg_bytes(input_crop))) as source:
                    pending.append(transform(source.convert("RGB")))
                metadata.append((row.image_id, name, reference_pred, correct_idx))
                if len(pending) >= 8:
                    flush()

            queue("baseline", crop)
            if status != "roi":
                continue  # Full-image fallbacks are not meaningful ROI perturbations.
            box = (g["crop_left"], g["crop_top"], g["crop_right"], g["crop_bottom"])
            if jpeg_bytes(image.crop(box)) != saved_path.read_bytes():
                raise ValueError(f"Computed ROI rectangle differs from archived input: {row.image_id}")
            for name, (variant_box, invalid_reason) in variant_boxes(box, image.size, mask).items():
                requested[name] += 1
                if invalid_reason:
                    excluded[f"{name}:{invalid_reason}"] += 1
                else:
                    queue(name, image.crop(variant_box))
        flush()

    if outcomes["baseline_replayed"] != len(selected):
        raise ValueError("Incomplete baseline smoke replay")
    result = {
        "experiment": "D27 controlled reference-ROI geometry sensitivity",
        "stage": "geometry-smoke-test",
        "fold": fold,
        "n_sample_images": len(selected),
        "n_roi_images": roi_status["roi"],
        "crop_status_counts": dict(roi_status),
        "variant_requested_counts": dict(requested),
        "variant_exclusions": dict(excluded),
        "variant_outcomes": {key: dict(per_variant[key]) for key in GEOMETRY_VARIANTS},
        "baseline_predictions_reproduced": outcomes["baseline_replayed"],
        "prediction_changes": outcomes["prediction_changed"],
        "regressions": outcomes["regression"],
        "corrections": outcomes["correction"],
        "no_writes": True,
        "limitations": "14-image engineering smoke test only, not performance evidence.",
    }
    print(json.dumps(result, indent=2))
    print("GEOMETRY SMOKE TEST PASS: no output files created")


def verify_replay_gate(fold, val, checkpoint):
    """A full-fold, byte-identical D22 replay is required for this fold."""
    gate_file = ROOT / f"reports/roi_geometry_sensitivity/d27_fold{fold}_reference_replay.json"
    if not gate_file.is_file():
        raise FileNotFoundError(f"Full replay gate missing: {gate_file.relative_to(ROOT)}")
    gate = json.loads(gate_file.read_text(encoding="utf-8"))
    required = {
        "stage": "full-fold-baseline-replay",
        "fold": fold,
        "n_checked": len(val),
        "exact_reference_prediction_matches": len(val),
        "jpeg_byte_identical": len(val),
        "D22_checkpoint_sha256": fingerprint(checkpoint),
    }
    for key, expected in required.items():
        if gate.get(key) != expected:
            raise ValueError(f"Stored full replay gate does not match on {key}")


VARIANT_FIELDNAMES = (
    "fold", "image_id", "lesion_id", "dx", "true_label",
    "reference_prediction", "reference_status", "variant", "eligible",
    "exclusion_reason", "baseline_crop_fraction", "variant_crop_fraction",
    "baseline_crop_left", "baseline_crop_top", "baseline_crop_right", "baseline_crop_bottom",
    "variant_crop_left", "variant_crop_top", "variant_crop_right", "variant_crop_bottom",
    "variant_prediction", "outcome", "baseline_true_probability", "variant_true_probability",
    "baseline_top2_logit_margin", "variant_top2_logit_margin",
)


def summarize_geometry_rows(rows, fold, gate_sha256, n_images, status_counts, device_type):
    """Calculate matched-population metrics, including six-way common support."""
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    variants = {}
    for name in GEOMETRY_VARIANTS:
        subset = [r for r in rows if r["variant"] == name]
        eligible = [r for r in subset if r["eligible"]]
        excluded = Counter(r["exclusion_reason"] for r in subset if not r["eligible"])
        labels = [r["true_label"] for r in eligible]
        baseline = [r["reference_prediction"] for r in eligible]
        predicted = [r["variant_prediction"] for r in eligible]
        changed = [r for r in eligible if r["variant_prediction"] != r["reference_prediction"]]
        results = Counter(r["outcome"] for r in eligible)
        metrics = {
            "requested": len(subset), "eligible": len(eligible),
            "eligible_lesions": len({r["lesion_id"] for r in eligible}),
            "excluded": dict(sorted(excluded.items())),
            "prediction_changes": len(changed),
            "regressions": results["regression"],
            "corrections": results["correction"],
            "wrong_to_other_wrong": results["wrong_to_other_wrong"],
            "reference_macro_f1_matched": None,
            "variant_macro_f1_matched": None,
            "delta_macro_f1_matched": None,
            "per_class": {},
        }
        if eligible:
            ref_f1 = float(f1_score(labels, baseline, labels=list(range(7)),
                                    average="macro", zero_division=0))
            var_f1 = float(f1_score(labels, predicted, labels=list(range(7)),
                                    average="macro", zero_division=0))
            metrics.update(reference_macro_f1_matched=ref_f1,
                           variant_macro_f1_matched=var_f1,
                           delta_macro_f1_matched=var_f1 - ref_f1)
            p0, r0, f0, sup = precision_recall_fscore_support(
                labels, baseline, labels=list(range(7)), zero_division=0)
            p1, r1, f1, _ = precision_recall_fscore_support(
                labels, predicted, labels=list(range(7)), zero_division=0)
            metrics["per_class"] = {
                class_name: {
                    "support": int(sup[i]),
                    "reference_recall": float(r0[i]), "variant_recall": float(r1[i]),
                    "reference_f1": float(f0[i]), "variant_f1": float(f1[i]),
                } for i, class_name in enumerate(CLASSES)
            }
        variants[name] = metrics

    ids = {r["image_id"] for r in rows if r["variant"] == GEOMETRY_VARIANTS[0]}
    for name in GEOMETRY_VARIANTS[1:]:
        if {r["image_id"] for r in rows if r["variant"] == name} != ids:
            raise ValueError("Different image ID coverage across geometry variants")
    common_ids = set(ids)
    for name in GEOMETRY_VARIANTS:
        common_ids &= {r["image_id"] for r in rows
                       if r["variant"] == name and r["eligible"]}
    common = {"n_images": len(common_ids),
              "n_lesions": len({r["lesion_id"] for r in rows if r["image_id"] in common_ids})}
    for name in GEOMETRY_VARIANTS:
        eligible = [r for r in rows if r["variant"] == name and r["image_id"] in common_ids]
        if common_ids:
            y = [r["true_label"] for r in eligible]
            ref = [r["reference_prediction"] for r in eligible]
            pred = [r["variant_prediction"] for r in eligible]
            ref_f1 = float(f1_score(y, ref, labels=list(range(7)),
                                    average="macro", zero_division=0))
            var_f1 = float(f1_score(y, pred, labels=list(range(7)),
                                    average="macro", zero_division=0))
            common[name] = {
                "flips": sum(a != b for a, b in zip(ref, pred)),
                "regressions": sum(r["outcome"] == "regression" for r in eligible),
                "corrections": sum(r["outcome"] == "correction" for r in eligible),
                "delta_macro_f1": var_f1 - ref_f1,
            }
        else:
            common[name] = {"flips": 0, "regressions": 0,
                            "corrections": 0, "delta_macro_f1": None}
    return {
        "experiment": "D27 controlled reference-mask ROI geometry sensitivity",
        "stage": "geometry-full-fold",
        "fold": fold,
        "n_images": n_images,
        "n_reference_roi": status_counts["roi"],
        "reference_crop_status_counts": dict(status_counts),
        "n_rows": len(rows),
        "d22_checkpoint_sha256": gate_sha256,
        "device_type": device_type,
        "variants": variants,
        "common_eligible_population": common,
        "fixed_parameters": {
            "baseline_roi_margin": 0.15,
            "position_shift_fraction_of_crop_dimension": 0.05,
            "scale_factors": [0.9, 1.1],
            "variant_eligibility": "ROI only; inside image; 100% reference-mask foreground retained",
            "preprocessing": "RGB; PIL resize to 224x224; default JPEG; ConvNeXt weights transforms",
            "training": "none; D22 classifier frozen; no U-Net inference",
        },
        "limitations": [
            "Selected-checkpoint development-fold inference, not independent test/clinical validation.",
            "Matched-only variant comparisons have different eligible image sets.",
            "Use common_eligible_population for direct comparisons across all six variants.",
            "Changes to crop size alter lesion scale and surrounding context together.",
            "Multiple variants per image are not independent observations; group by lesion in later analyses.",
            "No causal claim follows from these artificial input perturbations.",
        ],
    }


def geometry_full_fold(fold, checked, device_name):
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
    verify_replay_gate(fold, val, checkpoint)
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
                    raise ValueError(f"D22 replay mismatch before geometry analysis: {image_id}")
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
    return rows, report



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--geometry-smoke-test", action="store_true")
    mode.add_argument("--geometry-run", action="store_true")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)
    default_output = (
        f"reports/roi_geometry_sensitivity/d27_fold{args.fold}_geometry_variants.csv"
        if (args.geometry_smoke_test or args.geometry_run) else
        f"reports/roi_geometry_sensitivity/d27_fold{args.fold}_reference_replay.json"
    )
    destination = (ROOT / (args.output or Path(default_output))).resolve()
    try:
        if args.geometry_run:
            if destination.suffix != ".csv":
                raise ValueError("Geometry --output must have a .csv extension")
            summary_path = destination.with_suffix(".json")
            if summary_path.exists():
                raise FileExistsError(f"Geometry summary already exists: {summary_path}")
        checked = preflight(args.fold, destination)
        print(f"Preflight PASS: Fold {args.fold}, {len(checked[0])} unique images, "
              "archived masks/JPEGs/checkpoint and labels available")
        if args.dry_run:
            print("DRY RUN ONLY: no inference or output files created")
            return
        if args.geometry_smoke_test:
            geometry_smoke_test(args.fold, checked, args.device)
            return
        if args.geometry_run:
            import csv
            rows, report = geometry_full_fold(args.fold, checked, args.device)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=VARIANT_FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows)
            with summary_path.open("x", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
            print(json.dumps({
                "stage": report["stage"], "fold": report["fold"],
                "n_images": report["n_images"],
                "n_reference_roi": report["n_reference_roi"],
                "exact_reference_predictions_reproduced": report["exact_reference_predictions_reproduced"],
                "common_eligible_population": report["common_eligible_population"]["n_images"],
                "variant_counts": {name: {key: part[key] for key in (
                    "eligible", "prediction_changes", "regressions", "corrections",
                    "delta_macro_f1_matched")} for name, part in report["variants"].items()},
            }, indent=2))
            print("GEOMETRY FULL FOLD PASS; saved new CSV/JSON:",
                  destination.relative_to(ROOT), summary_path.relative_to(ROOT))
            return
        report = replay(args.fold, checked, args.smoke_test, args.device)
        print(json.dumps(report, indent=2))
        if args.smoke_test:
            print("SMOKE TEST PASS: no output files created")
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print("FULL REPLAY PASS; saved new report:", destination.relative_to(ROOT))
    except (ValueError, KeyError, OSError) as exc:
        ap.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
