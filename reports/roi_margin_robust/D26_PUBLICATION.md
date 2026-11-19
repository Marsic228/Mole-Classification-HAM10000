# D26 ROI training margin experiment

Fixed 15% ROI training margin versus a margin sampled uniformly from 10% to 20% for each training access, using five-fold lesion-safe development cross-validation. Random margin jitter did not improve predicted-mask performance compared with fixed 15%. This is development evaluation, not independent clinical validation.

## Scope and preserved protocol

The comparison uses the dedicated JPEG-matched `fixed15` control (`convnext_tiny_roi_jpeg_fixed15_seed123`) against `convnext_tiny_roi_jpeg_jitter10to20_seed123`. The earlier D22 family is `convnext_tiny_natural_ce_roi_margin15_seed123`; matching displayed scores do not make run/checkpoint identities interchangeable. Both arms crop original training images with reference masks, resize to 224 x 224, and perform the same in-memory JPEG round trip before the ConvNeXt weights transform. Fixed mode still calls `random.uniform(0.15, 0.15)`. Validation uses the existing fixed-15% reference-mask JPEGs; predicted-mask evaluation uses the existing D23 fold-specific exports with a 15% margin. Crop rules, fallbacks and source split folders remain unchanged.

Both arms use seed 123, ConvNeXt-Tiny with the final five feature modules and classifier trainable, batch size 8, natural sampling, cross-entropy, Adam at 1e-4, first-epoch learning-rate warmup from 1e-5, cosine scheduling to 1e-6, CutMix probability 0.5 and alpha 1.0, EMA decay 0.999, at most 15 epochs, and early-stopping patience 4. The saved best model contains EMA weights and is selected by strictly improving reference-validation macro F1. Predicted-mask results do not select the checkpoint. No experimental logic, crop rules, checkpoint selection or model configuration was changed during publication preparation; the two approved source files received only the three whitespace corrections recorded below.

Each training and comparison entry point requires `--fold 1..5`; there is no `--all-folds` flag. Training additionally requires `--mode fixed15` or `--mode jitter10to20`. Existing output guards reject occupied run names. Even training `--dry-run` checks for occupied outputs first; do not bypass that protection to run this archive again.

## Results from existing evidence

All numbers below are computed from the already saved JSON reports and prediction CSVs. No models were trained and no inference was repeated. Macro F1 uses the fixed seven-class order `akiec, bcc, bkl, df, mel, nv, vasc`.

| Fold | Validation images | Fixed reference F1 | Jitter reference F1 | Fixed predicted F1 | Jitter predicted F1 | Jitter minus fixed predicted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1707 | 0.777217 | 0.765965 | 0.788229 | 0.759159 | -0.029071 |
| 2 | 1706 | 0.734088 | 0.745707 | 0.724227 | 0.734152 | +0.009925 |
| 3 | 1706 | 0.756871 | 0.773850 | 0.742961 | 0.745278 | +0.002318 |
| 4 | 1705 | 0.736785 | 0.735777 | 0.736932 | 0.717840 | -0.019091 |
| 5 | 1706 | 0.751009 | 0.747792 | 0.720765 | 0.722437 | +0.001672 |

| Arm and ROI source | Fold-mean macro F1 | Sample SD across five folds | Pooled OOF macro F1 |
| --- | ---: | ---: | ---: |
| fixed15, reference | 0.751194 | 0.017390 | 0.752872 |
| fixed15, predicted | 0.742623 | 0.027058 | 0.743661 |
| jitter10to20, reference | 0.753818 | 0.015624 | 0.754501 |
| jitter10to20, predicted | 0.735773 | 0.016877 | 0.737184 |

Predicted-mask jitter-minus-fixed difference: -0.006849 in fold-mean macro F1 and -0.006477 in pooled OOF macro F1. Pooled OOF uses all 8,530 unique development images, each predicted only in its held-out fold. Fold means and pooled OOF are different aggregations. The SD is descriptive, not a confidence interval or significance test. The reference-validation scores also served checkpoint selection, so these data are not an independent test.

## Checkpoint identity

All ten local checkpoint files were available; their streamed SHA256 fingerprints matched the existing comparison reports. Files themselves remain excluded. The selected epochs below also match both the best summaries and the earliest maximum in each training history. Full checkpoint artifact paths are preserved in each fold JSON.

| Fold | Arm | Selected epoch | Completed epochs | SHA256 |
| --- | --- | ---: | ---: | --- |
| 1 | fixed15 | 14 | 15 | `33cc71c4562d20b76d93b9bef318d91305518c86871e584718b29d645d61a726` |
| 1 | jitter10to20 | 12 | 15 | `9113cee7c374b7dd851f5ce792bbba2aae7d6d8b82c151af702f9039bbcb6b2d` |
| 2 | fixed15 | 5 | 9 | `342e78e7c332c4bfd6bf1ff9f8e30a2923e59888d565f5118f86bbed391c76f4` |
| 2 | jitter10to20 | 12 | 15 | `37f67e06a005c7e8d0b4382bad77dc33513eef6f34e7f4cc45d3bf7c98891d62` |
| 3 | fixed15 | 7 | 11 | `290f065940a9c4de5baf2817b9323432049b514930a85f62b0670a9ba7fbf222` |
| 3 | jitter10to20 | 7 | 11 | `e98bd816a6cb50d1b73ef6c7f53279dd6f8998c6e088de891c390c8602c669c8` |
| 4 | fixed15 | 8 | 12 | `292227ad67441594411263513d68a214222c82e08d3203e88dc127a0e49c8360` |
| 4 | jitter10to20 | 9 | 13 | `0205a279d8ac0474b79bab3903d981f335b556160200a34608402c813cfd3661` |
| 5 | fixed15 | 12 | 15 | `8978f1d5da8dfe2dfc1f7d73702d0f4daa814a2a8da949a56a46e793b595a2ee` |
| 5 | jitter10to20 | 7 | 11 | `8ad6d1bd19aecf6b8625a9ffc95a1ad00c8a50c169ed618a5c2551c8dba28939` |

## Dependencies and reproducibility limits

Frozen assignment: `splits/ham10000_dev_cv_v1.csv`; SHA256 `a55ff247594caa882a0cd3c45daabaa056fa864bdba850bfb172b6a3b0a67248` matches `splits/ham10000_dev_cv_v1.json`. The assignment contains 8,530 unique image IDs and 6,349 lesions. Every prediction CSV matches the actual image IDs, lesion IDs and diagnoses for its frozen fold; train/validation lesion overlap is zero for all five folds.

The following transitive local Python dependencies already exist in Git and were left unchanged:

- `core/canonical_cv.py`
- `core/cross_validation_split.py`
- `core/train.py`
- `core/utils.py`
- `evaluation/compare_predicted_roi.py`
- `preprocessing/roi_crop.py`
- `preprocessing/split_config.py`
- `preprocessing/split_dataset.py`
- `preprocessing/validate_image_paths.py`

Existing `requirements.txt` supplies the third-party dependencies, including PyTorch, torchvision, NumPy, pandas, Pillow and scikit-learn. A per-run D26 environment/source snapshot was not found among the selected evidence; current requirements and current sources alone do not establish the exact historical execution environment or bitwise replay. The training source and shared dataset retain identical Python ASTs after the approved whitespace-only corrections. Their file-byte hashes intentionally change with formatting; experimental reports and checkpoint fingerprints do not change.

Rerunning requires separately obtained local data and artifacts: original `data/images` JPEGs, `Masks.zip`, `Masks_to_IsicId_mapping.csv`, the reference ROI tree `data/processed_roi_margin15_v1`, each `data/processed_roi_predicted_foldN_v1` tree and the ten selected checkpoints. These inputs are intentionally excluded from publication. Existing per-fold JSON reports preserve their checkpoint paths and SHA256 fingerprints. No missing experimental result was generated or replaced.

## Verification and privacy

- In-memory Python syntax checks passed for the four D26 source files.
- All 23 existing tests passed with `venv/Scripts/python.exe -B -m unittest discover -s tests -v` (including crop, consolidation and report-privacy tests). The existing test files `tests/test_phase2_consolidation.py` and `tests/test_report_path_privacy.py` are already tracked and unchanged; neither is part of the new staging selection.
- Both D26 command-line help checks passed. One Fold 1 comparison dry-run passed on CPU with 1,707 matched ordered IDs and a fresh, unused output prefix; it performed no inference or file writes.
- One training sample from each margin mode passed margin interval, tensor shape and class-order checks. The fixed-mode tensor matched its existing preprocessed reference JPEG exactly for that sample. This is a smoke check, not an assertion of exhaustive image equivalence.
- Every saved per-class metric, confusion matrix, accuracy, F1, ROI change/error count and arm-comparison field agreed with the corresponding CSV. Every history entry matched its existing individual epoch report, and all ten selected summaries agreed with the histories.
- All original numerical evidence, frozen splits and unrelated files retained their bytes. The inspection script font lookup was made portable by using Pillow font-name lookup instead of absolute system font paths; its original is preserved in an existing ignored local verification area. The subsequent approved formatting corrections remove spaces from the blank line at `core/cross_validation_dataset.py:232`, remove spaces from the blank line at `experiments/convnext/convnext_tiny_cv_train_roi_robust.py:529`, and remove that training script’s extra final blank line. All other source bytes and both Python ASTs are preserved. No inspection sheet was changed or regenerated.
- The original 35-file staged selection passed `python -B scripts/prepublish_check.py` with no heuristic findings. The expanded documentation selection and whitespace corrections still require approved restaging and a fresh staged-blob gate; working-tree checks do not substitute for that gate. A PASS cannot prove zero secrets.
- Source images, masks, datasets, checkpoints, generated PNGs, environments and local verification bundles are excluded. Individual epoch JSON reports and older raw/preflight pilot runs remain intact locally and are not selected; the selected training histories already contain the full epoch dictionaries.
- The three substantive whitespace issues have been corrected in the working files without converting their CRLF line endings. The ordinary `git diff --check` can still report CRLF as trailing whitespace under the current Git settings. A read-only diagnostic with `git -c core.whitespace=cr-at-eol diff --check` distinguishes those line-ending reports from actual trailing spaces; the required staged check must be repeated after approval. No Git attributes, configuration or broader formatting was changed.
- The original 35 files remain staged at their previously approved versions. The seven current source/documentation edits are not restaged, four documentation paths are additional to that original selection, and the two report indexes remain unchanged pending approval. After approval of all 41 paths, restage the reviewed source/docs, regenerate the indexes with the existing generator, stage the two generated files, and rerun the gate and complete staged review. No commit or push has been performed; each requires separate approval.

## Exact proposed publication selection

The expanded proposal contains 41 explicit paths: the original 35-file selection, four additional documentation files (`README.md`, `docs/research/README.md`, `docs/research/Diploma_Experiment_History.md`, `reports/segmentation/README.md`), and two report indexes (`reports/README.md`, `reports/MANIFEST.csv`) to regenerate only after approval. The original selection comprises four sources, five comparison JSONs, five prediction CSVs, ten best summaries, ten histories and this note. All requested numerical evidence is available. The shared dataset adds the existing `RandomMarginROIDataset`; only the approved whitespace correction changes its preparation-stage bytes.

Execute these commands from the repository root only after approval of this expanded exact list. The generator has no CLI options and indexes Git-tracked reports (including staged additions); stage the reviewed files first, then regenerate and restage only its two outputs. It reads working files and rewrites only `reports/README.md` and `reports/MANIFEST.csv`. The generator itself remains unchanged. No wildcard staging is used.

```powershell
$d26Files = @(
    'experiments/convnext/convnext_tiny_cv_train_roi_robust.py'
    'evaluation/compare_roi_margin_robust.py'
    'evaluation/visual_inspect_roi_margin_fold1.py'
    'core/cross_validation_dataset.py'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold1.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold1.csv'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold1_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold1_training_history.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold1_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold1_training_history.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold2.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold2.csv'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold2_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold2_training_history.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold2_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold2_training_history.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold3.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold3.csv'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold3_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold3_training_history.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold3_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold3_training_history.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold4.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold4.csv'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold4_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold4_training_history.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold4_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold4_training_history.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold5.json'
    'reports/roi_margin_robust/roi_jpeg_fixed_vs_jitter_fold5.csv'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold5_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_fixed15_seed123_fold5_training_history.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold5_best_summary.json'
    'reports/convnext_tiny_roi_jpeg_jitter10to20_seed123_fold5_training_history.json'
    'reports/roi_margin_robust/D26_PUBLICATION.md'
    'README.md'
    'docs/research/README.md'
    'docs/research/Diploma_Experiment_History.md'
    'reports/segmentation/README.md'
    'reports/README.md'
    'reports/MANIFEST.csv'
)
git add -- $d26Files
.\venv\Scripts\python.exe -B -m evaluation.build_reports_index
git add -- reports/README.md reports/MANIFEST.csv
python -B scripts/prepublish_check.py
git diff --cached --stat
git diff --cached --check
git diff --cached --
```

If the gate reports any finding, stop and investigate it without printing the matched value. A PASS is heuristic and does not replace staged diff review. No commit or push is authorized by this note.
