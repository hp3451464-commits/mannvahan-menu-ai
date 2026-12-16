import sys
import types
import unittest
from unittest.mock import patch

from content_safety import (
    ImageModerationError,
    check_image_with_claude,
    find_disallowed_text,
)


class ContentSafetyTests(unittest.TestCase):
    def test_local_filter_flags_english_and_romanized_marathi_terms(self):
        self.assertIsNotNone(find_disallowed_text("Replace item with a BITCH"))
        self.assertIsNotNone(find_disallowed_text("madarchod"))

    def test_local_filter_does_not_match_terms_inside_normal_words(self):
        self.assertIsNone(find_disallowed_text("Assorted chutney and classic dishes"))

    def test_claude_safe_response_allows_image(self):
        client = _FakeClient("SAFE")
        with patch.dict(
            sys.modules,
            {"anthropic": _fake_anthropic(client), "PIL": _fake_pil()},
        ):
            self.assertIsNone(check_image_with_claude(_png_bytes(), "test-key"))
        self.assertEqual(client.messages.request["model"], "claude-haiku-5-5")

    def test_claude_flag_response_returns_a_generic_warning(self):
        client = _FakeClient("FLAG")
        with patch.dict(
            sys.modules,
            {"anthropic": _fake_anthropic(client), "PIL": _fake_pil()},
        ):
            warning = check_image_with_claude(_png_bytes(), "test-key")
        self.assertIn("flagged", warning)

    def test_unclear_claude_response_is_flagged_for_manager_review(self):
        client = _FakeClient("Maybe")
        with patch.dict(
            sys.modules,
            {"anthropic": _fake_anthropic(client), "PIL": _fake_pil()},
        ):
            warning = check_image_with_claude(_png_bytes(), "test-key")
        self.assertIn("could not confirm", warning)

    def test_api_error_fails_closed(self):
        client = _FakeClient(error=_fake_anthropic_error())
        with patch.dict(
            sys.modules,
            {"anthropic": _fake_anthropic(client), "PIL": _fake_pil()},
        ):
            with self.assertRaises(ImageModerationError):
                check_image_with_claude(_png_bytes(), "test-key")

    def test_missing_api_key_fails_closed(self):
        with self.assertRaises(ImageModerationError):
            check_image_with_claude(_png_bytes(), "")


class _FakeAPIError(Exception):
    pass


def _png_bytes():
    return b"test image"


class _FakeImage:
    def convert(self, mode):
        return self

    def thumbnail(self, size):
        return None

    def save(self, output, **kwargs):
        output.write(b"normalized image")


def _fake_pil():
    return types.SimpleNamespace(
        Image=types.SimpleNamespace(open=lambda image: _FakeImage())
    )


class _FakeMessages:
    def __init__(self, answer=None, error=None):
        self.answer = answer
        self.error = error
        self.request = None

    def create(self, **request):
        self.request = request
        if self.error:
            raise self.error
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=self.answer)]
        )


class _FakeClient:
    def __init__(self, answer=None, error=None):
        self.messages = _FakeMessages(answer, error)


def _fake_anthropic(client):
    return types.SimpleNamespace(
        Anthropic=lambda **kwargs: client,
        APIError=_FakeAPIError,
    )


def _fake_anthropic_error():
    return _FakeAPIError


if __name__ == "__main__":
    unittest.main()
