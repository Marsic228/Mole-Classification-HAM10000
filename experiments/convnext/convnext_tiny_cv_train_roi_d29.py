import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import random
import copy

import argparse
from pathlib import Path

from core.canonical_cv import checksum, DEFAULT_CSV
from core.d29_splits import SPLIT_PATH
from evaluation.export_d29_training_roi import verify_exported_rois

import numpy as np

from sklearn.metrics import f1_score

from torch.utils.data import DataLoader
from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights,
)

from core.canonical_cv import get_fold_metadata
from core.cross_validation_dataset import CrossValidationDataset

from core.utils import count_images_per_class
from core.train import save_json, save_checkpoint, build_epoch_report


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none"
        )

        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()


TRAIN_SEED = 123
EMA_DECAY = 0.999
BASE_LR = 1e-4
WARMUP_START_FACTOR = 0.1
RUN_NAME = "convnext_tiny_natural_ce_predicted_roi_d29_seed123"


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_param, model_param in zip(
            ema_model.parameters(),
            model.parameters()
        ):
            ema_param.mul_(decay).add_(
                model_param,
                alpha=1.0 - decay
            )


def set_training_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


TRAINABLE_FEATURE_MODULES = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))


def run_validation_epoch_with_macro_f1(
    model,
    val_loader,
    loss_function,
    device
):
    model.eval()

    losses = []
    all_predictions = []
    all_labels = []

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.amp.autocast(
                "cuda",
                enabled=(device.type == "cuda")
            ):
                logits = model(images)
                loss = loss_function(logits, labels)

            losses.append(loss.item())

            predictions = logits.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )
            all_labels.extend(
                labels.cpu().tolist()
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    val_loss = sum(losses) / len(losses)
    val_accuracy = correct / total

    val_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(7)),
        average="macro",
        zero_division=0
    )

    return val_loss, val_accuracy, val_macro_f1


def apply_cutmix(images, labels, alpha=1.0):
    lam = np.random.beta(alpha, alpha)

    batch_size = images.size(0)
    index = torch.randperm(
        batch_size,
        device=images.device
    )

    labels_a = labels
    labels_b = labels[index]

    _, _, height, width = images.shape

    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = int(width * cut_ratio)
    cut_h = int(height * cut_ratio)

    cx = np.random.randint(width)
    cy = np.random.randint(height)

    x1 = np.clip(cx - cut_w // 2, 0, width)
    x2 = np.clip(cx + cut_w // 2, 0, width)
    y1 = np.clip(cy - cut_h // 2, 0, height)
    y2 = np.clip(cy + cut_h // 2, 0, height)

    mixed_images = images.clone()

    mixed_images[:, :, y1:y2, x1:x2] = (
        images[index, :, y1:y2, x1:x2]
    )

    lam = 1.0 - (
        (x2 - x1) * (y2 - y1)
        / (width * height)
    )

    return mixed_images, labels_a, labels_b, lam


def run_training_step_amp(
    model,
    images,
    labels,
    loss_function,
    optimizer,
    scaler,
    device,
    cutmix_alpha=1.0,
    cutmix_prob=0.5,
):
    optimizer.zero_grad()

    use_cutmix = np.random.rand() < cutmix_prob

    if use_cutmix:
        images, labels_a, labels_b, lam = apply_cutmix(
            images,
            labels,
            alpha=cutmix_alpha,
        )

    with torch.amp.autocast(
        "cuda",
        enabled=(device.type == "cuda")
    ):
        logits = model(images)

        if use_cutmix:
            loss = (
                lam * loss_function(logits, labels_a)
                + (1.0 - lam) * loss_function(logits, labels_b)
            )
        else:
            loss = loss_function(logits, labels)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    return loss.item()


def run_convnext_train_epoch(
    model,
    ema_model,
    train_loader,
    loss_function,
    optimizer,
    scaler,
    device,
    warmup=False,
):
    # Keep frozen modules in eval mode while training only
    # the last feature modules and classifier.
    model.eval()

    model.features[-TRAINABLE_FEATURE_MODULES:].train()
    model.classifier.train()

    losses = []

    for batch_idx, (images, labels) in enumerate(train_loader):
        # v17: only during epoch 1, gradually increase LR from
        # 0.1 * BASE_LR to BASE_LR across the training batches.
        # The existing epoch-level cosine scheduler remains unchanged.
        if warmup:
            warmup_progress = batch_idx / max(len(train_loader) - 1, 1)
            batch_lr = BASE_LR * (
                WARMUP_START_FACTOR
                + (1.0 - WARMUP_START_FACTOR) * warmup_progress
            )
            for group in optimizer.param_groups:
                group["lr"] = batch_lr

        images = images.to(device)
        labels = labels.to(device)

        loss = run_training_step_amp(
            model,
            images,
            labels,
            loss_function,
            optimizer,
            scaler,
            device
        )

        # v13: update EMA after the real Adam optimizer step.
        update_ema(
            ema_model,
            model,
            EMA_DECAY
        )

        losses.append(loss)

    return sum(losses) / len(losses)



def run_fold(fold_number, num_epochs=15, preflight=False, dry_run=False):
    run_name = RUN_NAME

    if preflight:
        run_name += "_preflight_e1"

    prefix = f"{run_name}_fold{fold_number}_"

    for directory in ("reports", "checkpoints"):
        if any(Path(directory).glob(f"{prefix}*")):
            raise FileExistsError(
                f"Existing outputs for {prefix}"
            )

    
    verify_exported_rois()

    provenance = {
        "experiment": "D29",
        "fold": fold_number,
        "canonical_sha256": checksum(DEFAULT_CSV),
        "pairwise_sha256": checksum(SPLIT_PATH),
        "roi_manifest_sha256": checksum(
            Path("reports/segmentation/d29_roi_export_v1/manifest.csv")
        ),
        "preflight": preflight,
        "primary_selection": "reference_roi",
        "secondary_selection": "predicted_roi",
    }


    set_training_seed(TRAIN_SEED)

    weights = ConvNeXt_Tiny_Weights.DEFAULT
    transform = weights.transforms()

    train_metadata, val_metadata = get_fold_metadata(
        fold_number
    )

    train_dataset = CrossValidationDataset(
        train_metadata,
        f"data/processed_roi_d29_training_v1/fold{fold_number}",
        transform=transform
    )


    val_dataset = CrossValidationDataset(
        val_metadata,
        "data/processed_roi_margin15_v1",
        transform=transform
    )


    predicted_val_metadata = val_metadata.copy()
    predicted_val_metadata["source_split"] = "val"

    predicted_val_dataset = CrossValidationDataset(
        predicted_val_metadata,
        f"data/processed_roi_predicted_fold{fold_number}_v1",
        transform=transform
    )

    from evaluation.compare_predicted_roi import validate_pairs

    validate_pairs(
        val_metadata,
        val_dataset,
        predicted_val_dataset
    )

    if dry_run:
        print(provenance)
        print(f"Training images: {len(train_dataset)}")
        print(f"Reference validation: {len(val_dataset)}")
        print(f"Predicted validation: {len(predicted_val_dataset)}")
        print("PASS: dry run completed")
        return


    class_counts = count_images_per_class(
        train_dataset
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False
    )


    predicted_val_loader = DataLoader(
        predicted_val_dataset,
        batch_size=8,
        shuffle=False,
        generator=torch.Generator().manual_seed(TRAIN_SEED)
    )


    model = convnext_tiny(weights=weights)

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.features[
        -TRAINABLE_FEATURE_MODULES:
    ].parameters():
        parameter.requires_grad = True

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(
        in_features,
        7
    )

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    model = model.to(DEVICE)

    ema_model = copy.deepcopy(model)
    ema_model.eval()

    for parameter in ema_model.parameters():
        parameter.requires_grad = False

    loss_function = nn.CrossEntropyLoss()

    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable_params,
        lr=BASE_LR
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=1e-6
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    history = []

    best_macro_f1 = -float("inf")
    best_epoch = None

    best_pred_macro_f1 = -float("inf")
    best_pred_epoch = None


    patience = 4
    epochs_without_improvement = 0

    for epoch in range(1, (1 if preflight else num_epochs) + 1):
        train_loss = run_convnext_train_epoch(
            model,
            ema_model,
            train_loader,
            loss_function,
            optimizer,
            scaler,
            DEVICE,
            warmup=(epoch == 1),
        )

        val_loss, val_accuracy, val_macro_f1 = (
            run_validation_epoch_with_macro_f1(
                ema_model,
                val_loader,
                loss_function,
                DEVICE
            )
        )


        pred_val_loss, pred_val_accuracy, pred_val_macro_f1 = (
            run_validation_epoch_with_macro_f1(
                ema_model,
                predicted_val_loader,
                loss_function,
                DEVICE
            )
        )


        current_lr = optimizer.param_groups[0]["lr"]

        epoch_report = build_epoch_report(
            epoch,
            train_loss,
            val_loss,
            val_accuracy
        )

        epoch_report["val_macro_f1"] = val_macro_f1

        epoch_report["pred_val_loss"] = pred_val_loss
        epoch_report["pred_val_accuracy"] = pred_val_accuracy
        epoch_report["pred_val_macro_f1"] = pred_val_macro_f1

        epoch_report["learning_rate"] = current_lr
        if epoch == 1:
            epoch_report["warmup_start_lr"] = BASE_LR * WARMUP_START_FACTOR
            epoch_report["warmup_end_lr"] = BASE_LR
            epoch_report["warmup_batches"] = len(train_loader)

        epoch_report["provenance"] = provenance

        history.append(epoch_report)

        if epoch == 1:
            print(
                f"  -> Warmup: {BASE_LR * WARMUP_START_FACTOR:.1e} "
                f"-> {BASE_LR:.1e} over {len(train_loader)} batches"
            )

        print(
            f"Fold {fold_number}: "
            f"epoch={epoch}, "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_accuracy={val_accuracy:.4f}, "
            f"val_macro_f1={val_macro_f1:.4f}, "
        )

        save_json(
            epoch_report,
            f"reports/{run_name}_fold{fold_number}_epoch_{epoch}_report.json"
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            # v17 checkpoint contains EMA weights (as in v13).
            save_checkpoint(
                ema_model,
                optimizer,
                epoch,
                epoch_report,
                f"checkpoints/{run_name}_fold{fold_number}_best.pt"
            )

            print(
                f"  -> New best checkpoint: "
                f"macro F1={best_macro_f1:.4f}"
            )

        else:
            epochs_without_improvement += 1

            print(
                f"  -> No improvement "
                f"({epochs_without_improvement}/{patience})"
            )


        print(
            f"Predicted ROI macro F1: "
            f"{pred_val_macro_f1:.4f}"
        )

        if pred_val_macro_f1 > best_pred_macro_f1:
            best_pred_macro_f1 = pred_val_macro_f1
            best_pred_epoch = epoch

            save_checkpoint(
                ema_model,
                optimizer,
                epoch,
                epoch_report,
                f"checkpoints/{run_name}_fold{fold_number}_best_predicted.pt"
            )

            print("  -> New best predicted-ROI checkpoint")


        # Warmup reaches BASE_LR at the end of epoch 1.
        # From epoch 2 onward, the LR matches the original v13 cosine schedule.
        scheduler.step()

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping fold {fold_number}. "
                f"Best epoch={best_epoch}, "
                f"best macro F1={best_macro_f1:.4f}"
            )
            break

    save_json(
        history,
        f"reports/{run_name}_fold{fold_number}_training_history.json"
    )

    best_summary = {
        "fold": fold_number,
        "train_seed": TRAIN_SEED,
        "ema_decay": EMA_DECAY,
        "warmup_start_factor": WARMUP_START_FACTOR,
        "warmup_epochs": 1,
        "best_epoch": best_epoch,
        "best_macro_f1": best_macro_f1,
        "best_pred_epoch": best_pred_epoch,
        "best_pred_macro_f1": best_pred_macro_f1,
        "provenance": provenance,
    }

    save_json(
        best_summary,
        f"reports/{run_name}_fold{fold_number}_best_summary.json"
    )

    return history



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fold", type=int,
        choices=range(1, 6), required=True
    )

    parser.add_argument(
        "--preflight", action="store_true"
    )

    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    start_time = time.perf_counter()

    
    run_fold(
        args.fold,
        num_epochs=15,
        preflight=args.preflight,
        dry_run=args.dry_run
    )


    elapsed = time.perf_counter() - start_time

    print(f"Elapsed time: {elapsed / 60:.1f} minutes")

