import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from paper_review_agents.cli import main
from paper_review_agents.formatting import format_review
from paper_review_agents.openreviewer import OpenReviewerUnavailableError
from paper_review_agents.pipeline import run_review


class FormattingCliTest(unittest.TestCase):
    def test_json_format_contains_serialized_decision(self) -> None:
        review = run_review("examples/sample_paper.txt")

        rendered = format_review(review, "json")

        self.assertIn('"decision"', rendered)
        self.assertIn('"dream_assessment"', rendered)
        self.assertIn(review.decision, rendered)

    def test_unknown_format_raises_value_error(self) -> None:
        review = run_review("examples/sample_paper.txt")

        with self.assertRaises(ValueError):
            format_review(review, "xml")

    def test_cli_writes_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "review.md"
            exit_code = main(
                [
                    "examples/sample_paper.txt",
                    "--format",
                    "markdown",
                    "--output",
                    str(output),
                ]
            )
            rendered = output.read_text(encoding="utf-8")

            self.assertEqual(exit_code, 0)
            self.assertIn("# Review Decision", rendered)
            self.assertIn("## DREAM Assessment", rendered)

    def test_cli_prints_to_stdout(self) -> None:
        buffer = io.StringIO()

        with redirect_stdout(buffer):
            exit_code = main(
                [
                    "examples/sample_paper.txt",
                    "--reviewer",
                    "heuristic",
                    "--format",
                    "markdown",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("# Review Decision", buffer.getvalue())
        self.assertIn("## DREAM Assessment", buffer.getvalue())

    def test_cli_reports_openreviewer_backend_errors(self) -> None:
        with patch(
            "paper_review_agents.cli.run_review",
            side_effect=OpenReviewerUnavailableError("backend unavailable"),
        ):
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                exit_code = main(
                    [
                        "examples/sample_paper.txt",
                        "--reviewer",
                        "openreviewer",
                        "--format",
                        "markdown",
                    ]
                )

        self.assertEqual(exit_code, 2)
        self.assertIn("backend unavailable", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
