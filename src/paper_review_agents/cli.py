from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_review_agents.document import DocumentReadError
from paper_review_agents.formatting import format_review
from paper_review_agents.openreviewer import OPENREVIEWER_MODEL, OpenReviewerUnavailableError
from paper_review_agents.pipeline import run_review


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper-review",
        description="Run a multi-agent academic paper review pipeline.",
    )
    parser.add_argument("input", help="Path to a .txt, .md, or .pdf paper.")
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format.",
    )
    parser.add_argument(
        "--output",
        help="Optional file path for the generated review. Prints to stdout when omitted.",
    )
    parser.add_argument(
        "--reviewer",
        choices=["heuristic", "openreviewer"],
        default="heuristic",
        help="Reviewer backend to use.",
    )
    parser.add_argument(
        "--openreviewer-endpoint",
        help="OpenAI-compatible endpoint serving maxidl/Llama-OpenReviewer-8B.",
    )
    parser.add_argument(
        "--openreviewer-model",
        default=OPENREVIEWER_MODEL,
        help="OpenReviewer model name for local Transformers or endpoint inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        review = run_review(
            args.input,
            reviewer=args.reviewer,
            openreviewer_endpoint=args.openreviewer_endpoint,
            openreviewer_model=args.openreviewer_model,
        )
        rendered = format_review(review, args.format)
    except (DocumentReadError, OpenReviewerUnavailableError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
