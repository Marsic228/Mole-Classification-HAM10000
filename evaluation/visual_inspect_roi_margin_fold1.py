"""Create read-only ROI comparison sheets from existing Fold 1 exports.

Put this file at evaluation/visual_inspect_roi_margin_fold1.py and run from
repository root:

    python -m evaluation.visual_inspect_roi_margin_fold1

The script does not train or rerun U-Net and never alters source images.
Keep the generated inspection sheets local; do not stage them for publication.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from core.canonical_cv import get_fold_metadata


ROOT = Path(__file__).resolve().parents[1]
FOLD = 1
IDS = [
    "ISIC_0028897", "ISIC_0032921", "ISIC_0033415", "ISIC_0033594",
    "ISIC_0026909", "ISIC_0029913", "ISIC_0025089", "ISIC_0030602",
    "ISIC_0029578", "ISIC_0033325", "ISIC_0032675", "ISIC_0025228",
]
PREDICTIONS = ROOT / "reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold1.csv"
ORIGINALS = ROOT / "data/images"
REFERENCE = ROOT / "data/processed_roi_margin15_v1"
PREDICTED = ROOT / "data/processed_roi_predicted_fold1_v1"
OUTPUT = ROOT / "reports/roi_margin_robust"



def font(size):
    for candidate in (
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def prepare():
    if len(IDS) != len(set(IDS)):
        raise ValueError("Duplicate image IDs in inspection shortlist")
    if not PREDICTIONS.is_file():
        raise FileNotFoundError(f"Predictions CSV is missing: {PREDICTIONS}")

    predictions = pd.read_csv(PREDICTIONS, dtype=str)
    required = {"image_id", "lesion_id", "true_label", "fixed15_reference",
                "fixed15_predicted", "jitter_reference", "jitter_predicted"}
    if not required.issubset(predictions.columns):
        raise ValueError("Predictions CSV is missing required columns")
    if predictions.image_id.duplicated().any():
        raise ValueError("Duplicate image IDs in prediction CSV")
    predictions = predictions.set_index("image_id")

    # Frozen Fold 1 metadata tells us the reference JPEG's ORIGINAL source_split.
    # Predicted-mask exports always use the folder named 'val'.
    _, validation = get_fold_metadata(FOLD)
    if validation.image_id.duplicated().any():
        raise ValueError("Duplicate IDs in canonical Fold 1 validation")
    validation = validation.set_index("image_id")

    items = []
    for image_id in IDS:
        if image_id not in validation.index or image_id not in predictions.index:
            raise ValueError(f"Not present in canonical validation and CSV: {image_id}")
        meta = validation.loc[image_id]
        pred = predictions.loc[image_id]
        if meta.dx != pred.true_label or meta.lesion_id != pred.lesion_id:
            raise ValueError(f"Class or lesion mismatch: {image_id}")
        name = f"{image_id}_224x224.jpg"
        paths = (
            ORIGINALS / f"{image_id}.jpg",
            REFERENCE / meta.source_split / meta.dx / name,
            PREDICTED / "val" / meta.dx / name,
        )
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Image missing: {path}")
        items.append((image_id, meta.lesion_id, pred, paths))

    outputs = [OUTPUT / f"roi_fold1_visual_part{n}.png" for n in range(1, 4)]
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing inspection sheet: {path}")
    return items, outputs


def image_tile(path, size=(285, 220)):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
        tile = Image.new("RGB", size, "#F1F3F5")
        tile.paste(image, ((size[0] - image.width) // 2,
                           (size[1] - image.height) // 2))
        return tile


def draw_sheet(items, filename, index):
    width, height = 945, 1410
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title, body, small = font(20), font(15), font(12)
    draw.text((25, 15), f"Fold 1 ROI comparison — part {index}/3", font=title, fill="black")
    draw.text((25, 43), "Original image  |  Reference-mask ROI  |  Predicted-mask ROI", font=body, fill="#333333")
    draw.text((25, 64), "Both ROI exports use a 15% margin; labels below come from the paired CSV.", font=small, fill="#555555")

    xs = (25, 330, 635)
    header_y = 93
    row_height = 325
    for row_index, (image_id, lesion_id, pred, paths) in enumerate(items):
        y = header_y + row_index * row_height
        draw.line((25, y - 5, 920, y - 5), fill="#CCCCCC", width=2)
        draw.text((25, y + 2), f"{image_id}   |   lesion {lesion_id}   |   true: {pred.true_label}", font=body, fill="black")
        draw.text((25, y + 25),
                  f"Fixed: {pred.fixed15_reference} -> {pred.fixed15_predicted}     "
                  f"Jitter: {pred.jitter_reference} -> {pred.jitter_predicted}",
                  font=body, fill="#333333")
        names = ("Original (full image)", "Reference ROI (15%)", "Predicted ROI (15%)")
        for x, path, label in zip(xs, paths, names):
            image.paste(image_tile(path), (x, y + 61))
            draw.text((x, y + 287), label, font=body, fill="black")
    filename.parent.mkdir(parents=True, exist_ok=True)
    # Use exclusive creation to avoid accidental overwrite even in a race.
    with filename.open("xb") as stream:
        image.save(stream, "PNG")


def main():
    items, outputs = prepare()  # All paths and collision checks before any write.
    for part in range(3):
        draw_sheet(items[part * 4:(part + 1) * 4], outputs[part], part + 1)
        print("Created:", outputs[part].relative_to(ROOT).as_posix())
    print("All 12 cases rendered; original files unchanged. Do not stage PNGs in Git.")


if __name__ == "__main__":
    main()
