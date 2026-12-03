import unittest
from itertools import combinations

from evaluation.build_reports_index import REPORTS, category, run_for, segmentation_report_for


class ReportIndexClassificationTests(unittest.TestCase):
    def test_all_ten_d29_pairs_keep_separate_runs_and_blank_folds(self):
        types = {
            "best_validation_per_image.csv": "pairwise selected-validation Dice/IoU",
            "history.json": "pairwise segmentation training history",
            "run_summary.json": "pairwise segmentation run summary",
        }
        for first, second in combinations(range(1, 6), 2):
            run = f"small_unet_d29_pair{first}_{second}_seed123"
            for name, kind in types.items():
                with self.subTest(run=run, name=name):
                    path = REPORTS / "segmentation" / run / name
                    self.assertEqual(segmentation_report_for(path), (run, "", kind))
                    self.assertEqual(category(run), "Segmentation and automatic ROI")

    def test_d29_export_manifest_has_its_own_run(self):
        path = REPORTS / "segmentation/d29_roi_export_v1/manifest.csv"
        run = "d29_roi_export_v1"
        self.assertEqual(segmentation_report_for(path), (run, "", "training ROI export manifest"))
        self.assertEqual(category(run), "Segmentation and automatic ROI")

    def test_d29_evaluation_uses_real_outer_folds_and_a_shared_run(self):
        directory = REPORTS / "d29_evaluation"
        run = "d29_evaluation"
        self.assertEqual(run_for(directory / "summary.json", []), (run, "", "five-fold evaluation summary"))
        for fold in range(1, 6):
            for extension, kind in [
                ("csv", "per-image evaluation predictions"),
                ("json", "fold evaluation summary"),
            ]:
                with self.subTest(fold=fold, extension=extension):
                    path = directory / f"fold{fold}.{extension}"
                    self.assertEqual(run_for(path, []), (run, str(fold), kind))
        self.assertEqual(category(run), "ConvNeXt")
        self.assertEqual(run_for(REPORTS / "fold1.json", []), ("Other reports", "", "artifact"))

    def test_rejects_invalid_pairs_and_unknown_segmentation_artifacts(self):
        paths = [
            "small_unet_d29_pair2_1_seed123/history.json",
            "small_unet_d29_pair3_3_seed123/history.json",
            "small_unet_d29_pair0_1_seed123/history.json",
            "small_unet_d29_pair1_6_seed123/history.json",
            "small_unet_d29_pair01_2_seed123/history.json",
            "small_unet_d29_pair1_2_seed124/history.json",
            "small_unet_d29_pair1_2_seed123/extra.json",
            "small_unet_d29_pair1_2_seed123/extra/history.json",
            "d29_roi_export_v1/extra.csv",
            "small_unet_fold1_seed123/run_summary.json",
            "unknown/history.json",
        ]
        for relative in paths:
            with self.subTest(relative=relative):
                with self.assertRaisesRegex(ValueError, "Unrecognized segmentation report"):
                    segmentation_report_for(REPORTS / "segmentation" / relative)

    def test_preserves_historical_segmentation_classification(self):
        examples = {
            "README.md": ("segmentation_documentation", "", "evidence guide"),
            "phase2_verification/retention_manifest.json": (
                "phase2_verification", "", "retention inventory"),
            "small_unet_fold2_seed123/history.json": (
                "small_unet_seed123", "2", "segmentation training history"),
            "small_unet_fold5_seed123/roi_geometry_diagnostic_fold5.csv": (
                "roi_geometry_diagnostic", "5", "per-image original-resolution geometry"),
        }
        for relative, expected in examples.items():
            with self.subTest(relative=relative):
                self.assertEqual(
                    segmentation_report_for(REPORTS / "segmentation" / relative), expected
                )
        with self.assertRaisesRegex(ValueError, "Conflicting directory/filename folds"):
            segmentation_report_for(
                REPORTS / "segmentation/small_unet_fold1_seed123/roi_geometry_diagnostic_fold2.csv"
            )
