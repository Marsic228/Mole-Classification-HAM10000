"""Exercise the gate against staged-blob fixtures without touching the Git index."""
from contextlib import redirect_stdout
import io
import re
import unittest
from unittest.mock import patch

from scripts import prepublish_check as gate


class ReviewedBlobTests(unittest.TestCase):
    split = "splits/d29_pairwise_seed123.csv"
    manifest = "reports/segmentation/d29_roi_export_v1/manifest.csv"

    def run_gate(self, path, data):
        blob = "fixture"
        with (
            patch.object(gate, "staged_paths", return_value=[path]),
            patch.object(gate, "index_entries", return_value={path: ("100644", blob, "0")}),
            patch.object(gate, "object_sizes", return_value={blob: ("blob", len(data))}),
            patch.object(gate, "object_contents", return_value={blob: data}),
            redirect_stdout(io.StringIO()) as output,
        ):
            result = gate.main()
        return result, output.getvalue()

    def test_only_reviewed_originals_pass(self):
        self.assertEqual(set(gate.REVIEWED_OVERSIZED), {self.split, self.manifest})
        self.assertEqual(gate.MAX_TEXT_BYTES, 2 * 1024 * 1024)
        for path in (self.split, self.manifest):
            with self.subTest(path=path):
                result, message = self.run_gate(path, (gate.ROOT / path).read_bytes())
                self.assertEqual(result, 0, message)

    def test_unapproved_path_and_size_changes_block(self):
        data = (gate.ROOT / self.split).read_bytes()
        for path, content, reason in (
            ("splits/copy.csv", data, "byte review limit"),
            (self.split, data[:-1], "reviewed blob size mismatch"),
            (self.split, b"small", "reviewed blob size mismatch"),
        ):
            with self.subTest(path=path, size=len(content)):
                result, message = self.run_gate(path, content)
                self.assertEqual(result, 1)
                self.assertIn(reason, message)

    def test_same_size_substitution_blocks(self):
        data = (gate.ROOT / self.manifest).read_bytes()
        result, message = self.run_gate(self.manifest, b"X" + data[1:])
        self.assertEqual(result, 1)
        self.assertIn("reviewed blob SHA256 mismatch", message)

    def test_privacy_finding_on_last_line_blocks_even_with_matching_digest(self):
        for path in (self.split, self.manifest):
            data = (gate.ROOT / path).read_bytes()
            lines = data.decode("utf-8").splitlines()
            detector = ("fixture finding", re.compile("^" + re.escape(lines[-1]) + "$"))
            with self.subTest(path=path), patch.object(gate, "SENSITIVE", (detector,)):
                result, message = self.run_gate(path, data)
                self.assertEqual(result, 1)
                self.assertIn(f"{path}:{len(lines)}: fixture finding", message)
