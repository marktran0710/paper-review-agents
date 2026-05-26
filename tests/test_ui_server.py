import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from paper_review_agents.ui_server import ReviewUIRequestHandler


class UIServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), ReviewUIRequestHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_index_page_serves_ui(self) -> None:
        body = urllib.request.urlopen(self.base_url + "/", timeout=10).read().decode("utf-8")

        self.assertIn("Review Workspace", body)
        self.assertIn("/static/app.js", body)

    def test_sample_endpoint_returns_text(self) -> None:
        body = urllib.request.urlopen(self.base_url + "/api/sample", timeout=10).read()
        payload = json.loads(body.decode("utf-8"))

        self.assertIn("Retrieval-Augmented Review Assistants", payload["text"])

    def test_review_endpoint_accepts_pasted_text(self) -> None:
        boundary = "----PaperReviewBoundary"
        body = _multipart(
            boundary,
            {
                "reviewer": "heuristic",
                "paper_text": "# Test Paper\n\nAbstract\nA method.\n\nMethod\nWe test.\n\nExperiments\nResults.",
            },
        )
        request = urllib.request.Request(
            self.base_url + "/api/review",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )

        payload = json.loads(urllib.request.urlopen(request, timeout=20).read().decode("utf-8"))

        self.assertIn("review", payload)
        self.assertIn("markdown", payload)
        self.assertIn("dream_assessment", payload["review"])

    def test_review_endpoint_rejects_empty_input(self) -> None:
        boundary = "----PaperReviewBoundary"
        body = _multipart(boundary, {"reviewer": "heuristic"})
        request = urllib.request.Request(
            self.base_url + "/api/review",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )

        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(request, timeout=10)

        self.assertEqual(raised.exception.code, 400)


def _multipart(boundary: str, fields: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    for name, value in fields.items():
        buffer.write(f"--{boundary}\r\n".encode("utf-8"))
        buffer.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        buffer.write(value.encode("utf-8"))
        buffer.write(b"\r\n")
    buffer.write(f"--{boundary}--\r\n".encode("utf-8"))
    return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
