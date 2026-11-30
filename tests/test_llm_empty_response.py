import unittest
from types import SimpleNamespace

from lightrag.llm import EmptyLLMResponseError, _require_response_content


def response_with(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


class EmptyLLMResponseTests(unittest.TestCase):
    def test_valid_content_is_returned(self):
        response = response_with("answer")

        self.assertEqual(_require_response_content(response), "answer")

    def test_null_content_reports_provider_metadata(self):
        response = response_with(
            None,
            finish_reason="content_filter",
            refusal="blocked by provider",
        )

        with self.assertRaisesRegex(
            EmptyLLMResponseError,
            "finish_reason='content_filter'.*refusal='blocked by provider'",
        ) as caught:
            _require_response_content(response)
        self.assertEqual(caught.exception.finish_reason, "content_filter")
        self.assertEqual(caught.exception.refusal, "blocked by provider")

    def test_missing_choices_is_reported(self):
        with self.assertRaisesRegex(EmptyLLMResponseError, "no choices"):
            _require_response_content(SimpleNamespace(choices=[]))


if __name__ == "__main__":
    unittest.main()
