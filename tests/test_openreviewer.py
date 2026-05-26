import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from paper_review_agents.agents import PaperQAAgent
from paper_review_agents.openreviewer import (
    OPENREVIEWER_MODEL,
    OpenAICompatibleOpenReviewerClient,
    OpenReviewerReviewerAgent,
    OpenReviewerUnavailableError,
    TransformersOpenReviewerClient,
    _default_client,
    create_openreviewer_messages,
    parse_openreviewer_markdown,
)


class FakeOpenReviewerClient:
    def generate_review(self, paper_text: str, review_template: str) -> str:
        self.paper_text = paper_text
        self.review_template = review_template
        return """# Review

## Summary
The paper proposes a retrieval-based review assistant.

## Strengths
- Clear motivation and review workflow.
- Useful evidence tracing idea.

## Weaknesses
- The evaluation is small.
- Citation handling is limited.

## Questions
- Can the authors test on real conference submissions?

## Rating
6: marginally above the acceptance threshold
"""


class ChatCompletionHandler(BaseHTTPRequestHandler):
    response_body = {
        "choices": [
            {"message": {"content": "## Summary\nEndpoint-generated review.\n\n## Rating\n8: accept"}}
        ]
    }
    last_payload: dict | None = None

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        ChatCompletionHandler.last_payload = json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(ChatCompletionHandler.response_body).encode("utf-8"))

    def log_message(self, format: str, *args) -> None:
        return


class OpenReviewerTest(unittest.TestCase):
    def test_create_messages_contains_paper_and_template(self) -> None:
        messages = create_openreviewer_messages("paper text", "## Rating")

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("## Rating", messages[0]["content"])
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("paper text", messages[1]["content"])

    def test_parse_openreviewer_markdown(self) -> None:
        parsed = parse_openreviewer_markdown(
            """# Review
## Summary
Summary text.
## Strengths
1. Strong idea
## Weaknesses
- Needs more experiments
## Questions
- Why this setup?
## Rating
8: accept
"""
        )

        self.assertEqual(parsed.summary, "Summary text.")
        self.assertEqual(parsed.strengths, ["Strong idea"])
        self.assertEqual(parsed.weaknesses, ["Needs more experiments"])
        self.assertEqual(parsed.questions, ["Why this setup?"])
        self.assertEqual(parsed.rating, 8)

    def test_openreviewer_agent_uses_client_output(self) -> None:
        paper, index = PaperQAAgent().run("examples/sample_paper.txt")
        client = FakeOpenReviewerClient()
        draft = OpenReviewerReviewerAgent(client=client).run(paper, index)

        self.assertEqual(draft.preliminary_decision, "Weak Accept")
        self.assertIn("Clear motivation and review workflow.", draft.strengths)
        self.assertIn("The evaluation is small.", draft.weaknesses)
        self.assertTrue(draft.dream_assessment)
        self.assertIn("Retrieval-Augmented Review Assistants", client.paper_text)
        self.assertIn("## Rating", client.review_template)

    def test_openai_compatible_client_posts_chat_completion_payload(self) -> None:
        ChatCompletionHandler.last_payload = None
        ChatCompletionHandler.response_body = {
            "choices": [
                {"message": {"content": "## Summary\nEndpoint-generated review.\n\n## Rating\n8: accept"}}
            ]
        }
        server = HTTPServer(("127.0.0.1", 0), ChatCompletionHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            client = OpenAICompatibleOpenReviewerClient(endpoint=endpoint, model=OPENREVIEWER_MODEL)

            review = client.generate_review("paper body", "## Rating")

            self.assertIn("Endpoint-generated review", review)
            self.assertIsNotNone(ChatCompletionHandler.last_payload)
            assert ChatCompletionHandler.last_payload is not None
            self.assertEqual(ChatCompletionHandler.last_payload["model"], OPENREVIEWER_MODEL)
            self.assertEqual(ChatCompletionHandler.last_payload["messages"][1]["role"], "user")
            self.assertIn("paper body", ChatCompletionHandler.last_payload["messages"][1]["content"])
        finally:
            server.shutdown()
            server.server_close()

    def test_openai_compatible_client_rejects_unexpected_response(self) -> None:
        ChatCompletionHandler.response_body = {"unexpected": []}
        server = HTTPServer(("127.0.0.1", 0), ChatCompletionHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            client = OpenAICompatibleOpenReviewerClient(endpoint=endpoint)

            with self.assertRaises(OpenReviewerUnavailableError):
                client.generate_review("paper body", "## Rating")
        finally:
            server.shutdown()
            server.server_close()

    def test_default_client_uses_endpoint_when_env_is_set(self) -> None:
        original = __import__("os").environ.get("OPENREVIEWER_ENDPOINT")
        try:
            __import__("os").environ["OPENREVIEWER_ENDPOINT"] = "http://127.0.0.1:9999"
            client = _default_client(endpoint=None, model=OPENREVIEWER_MODEL)

            self.assertIsInstance(client, OpenAICompatibleOpenReviewerClient)
        finally:
            if original is None:
                __import__("os").environ.pop("OPENREVIEWER_ENDPOINT", None)
            else:
                __import__("os").environ["OPENREVIEWER_ENDPOINT"] = original

    def test_default_client_without_endpoint_uses_transformers_client(self) -> None:
        original = __import__("os").environ.pop("OPENREVIEWER_ENDPOINT", None)
        try:
            client = _default_client(endpoint=None, model=OPENREVIEWER_MODEL)

            self.assertIsInstance(client, TransformersOpenReviewerClient)
        finally:
            if original is not None:
                __import__("os").environ["OPENREVIEWER_ENDPOINT"] = original


if __name__ == "__main__":
    unittest.main()
