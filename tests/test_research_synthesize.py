import tempfile
import unittest
from pathlib import Path

from odin.research_synthesize import _validate_distinct_paths


class ResearchSynthesisCliPathTests(unittest.TestCase):
    def test_accepts_four_distinct_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _validate_distinct_paths(
                root / "report.json",
                root / "checkpoint.pt",
                root / "output.json",
                root / "output.md",
            )

    def test_rejects_output_overwriting_report_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "report.json"
            checkpoint = root / "checkpoint.pt"
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                _validate_distinct_paths(report, checkpoint, report, root / "out.md")
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                _validate_distinct_paths(report, checkpoint, root / "out.json", checkpoint)

    def test_rejects_json_and_markdown_output_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "same.json"
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                _validate_distinct_paths(
                    Path(directory) / "report.json",
                    Path(directory) / "checkpoint.pt",
                    output,
                    output,
                )


if __name__ == "__main__":
    unittest.main()
