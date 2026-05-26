from __future__ import annotations

import cgi
import json
import mimetypes
import re
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from paper_review_agents.document import DocumentReadError
from paper_review_agents.formatting import format_review
from paper_review_agents.openreviewer import OpenReviewerUnavailableError
from paper_review_agents.pipeline import run_review

STATIC_DIR = Path(__file__).with_name("web")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


class ReviewUIRequestHandler(BaseHTTPRequestHandler):
    server_version = "PaperReviewAgentsUI/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/api/health":
            self._send_json({"ok": True})
            return
        if parsed.path == "/api/sample":
            sample_path = _project_root() / "examples" / "sample_paper.txt"
            self._send_json({"text": sample_path.read_text(encoding="utf-8")})
            return
        if parsed.path.startswith("/static/"):
            relative = parsed.path.removeprefix("/static/")
            target = (STATIC_DIR / relative).resolve()
            if not _is_relative_to(target, STATIC_DIR.resolve()) or not target.exists():
                self._send_error(HTTPStatus.NOT_FOUND, "Static asset not found.")
                return
            content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            if target.suffix in {".js", ".css"}:
                content_type += "; charset=utf-8"
            self._send_file(target, content_type)
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Route not found.")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/review":
            self._send_error(HTTPStatus.NOT_FOUND, "Route not found.")
            return

        try:
            fields = self._read_multipart()
            reviewer = fields.get("reviewer") or "heuristic"
            endpoint = fields.get("openreviewer_endpoint") or None
            input_path = self._materialize_input(fields)
            review = run_review(
                str(input_path),
                reviewer=reviewer,
                openreviewer_endpoint=endpoint,
            )
            self._send_json(
                {
                    "review": review.to_dict(),
                    "markdown": format_review(review, "markdown"),
                }
            )
        except (DocumentReadError, OpenReviewerUnavailableError, ValueError) as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Review failed: {exc}")

    def log_message(self, format: str, *args) -> None:
        return

    def _read_multipart(self) -> dict[str, object]:
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            raise ValueError("Expected multipart/form-data request.")
        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": content_type,
                "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
            },
        )
        fields: dict[str, object] = {}
        for key in form.keys():
            item = form[key]
            if isinstance(item, list):
                item = item[0]
            if item.filename:
                fields[key] = {
                    "filename": item.filename,
                    "content": item.file.read(),
                }
            else:
                fields[key] = item.value
        return fields

    def _materialize_input(self, fields: dict[str, object]) -> Path:
        upload = fields.get("paper_file")
        paper_text = str(fields.get("paper_text") or "").strip()
        upload_dir = _upload_dir()
        if isinstance(upload, dict) and upload.get("content"):
            filename = _safe_filename(str(upload.get("filename") or "paper.txt"))
            path = upload_dir / filename
            path.write_bytes(upload["content"])  # type: ignore[arg-type]
            return path
        if paper_text:
            path = upload_dir / "pasted_paper.md"
            path.write_text(paper_text, encoding="utf-8")
            return path
        raise ValueError("Provide a paper file or pasted paper text.")

    def _send_file(self, path: Path, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(path.read_bytes())

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def run_ui(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    server = ThreadingHTTPServer((host, port), ReviewUIRequestHandler)
    print(f"Paper Review Agents UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the Paper Review Agents web UI.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    run_ui(host=args.host, port=args.port)
    return 0


def _upload_dir() -> Path:
    path = _project_root() / ".paper_review_uploads"
    path.mkdir(exist_ok=True)
    return path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _safe_filename(filename: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    return name or "paper.txt"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
