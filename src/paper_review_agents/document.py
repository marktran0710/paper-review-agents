from __future__ import annotations

from pathlib import Path

from paper_review_agents.models import Document, DocumentPage


class DocumentReadError(RuntimeError):
    """Raised when an input document cannot be parsed."""


def read_document(path: str | Path) -> Document:
    source = Path(path)
    if not source.exists():
        raise DocumentReadError(f"Input document does not exist: {source}")

    suffix = source.suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return _read_text_document(source)
    if suffix == ".pdf":
        return _read_pdf_document(source)

    raise DocumentReadError(
        f"Unsupported input type '{suffix}'. Use .txt, .md, or .pdf."
    )


def _read_text_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8")
    pages = [DocumentPage(number=1, text=text)]
    return Document(path=str(path), title=_title_from_text(path, text), pages=pages)


def _read_pdf_document(path: Path) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentReadError(
            "PDF input requires the optional 'pypdf' dependency. "
            "Install with: pip install -e \".[pdf]\""
        ) from exc

    reader = PdfReader(str(path))
    pages: list[DocumentPage] = []
    for index, page in enumerate(reader.pages, start=1):
        pages.append(DocumentPage(number=index, text=page.extract_text() or ""))

    text = "\n\n".join(page.text for page in pages)
    return Document(path=str(path), title=_title_from_text(path, text), pages=pages)


def _title_from_text(path: Path, text: str) -> str:
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return path.stem.replace("_", " ").replace("-", " ").title()
