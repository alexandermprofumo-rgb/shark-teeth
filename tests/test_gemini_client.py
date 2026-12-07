"""Tests GeminiClient without a real API key."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from shark_teeth.gemini_client import GeminiClient


class TestDryRun:
    def test_returns_empty_json_object(self):
        client = GeminiClient(dry_run=True)
        result = client.generate("hello")
        assert result == "{}"

    def test_generate_json_returns_empty_dict(self):
        client = GeminiClient(dry_run=True)
        result = client.generate_json("hello")
        assert result == {}

    def test_no_api_client_created_until_needed(self):
        # In dry-run mode we still create the genai.Client, but we never
        # call generate_content, verify by patching it.
        with patch("shark_teeth.gemini_client.genai.Client") as MockClient:
            client = GeminiClient(dry_run=True)
            client.generate("some prompt")
            instance = MockClient.return_value
            instance.models.generate_content.assert_not_called()


class TestCodeFenceStripping:
    def test_strips_json_fence(self):
        client = GeminiClient(dry_run=True)
        raw = '```json\n{"key": "value"}\n```'
        assert client._strip_fences(raw) == '{"key": "value"}'

    def test_strips_plain_fence(self):
        client = GeminiClient(dry_run=True)
        raw = '```\n{"a": 1}\n```'
        assert client._strip_fences(raw) == '{"a": 1}'

    def test_no_fence_unchanged(self):
        client = GeminiClient(dry_run=True)
        raw = '{"a": 1}'
        assert client._strip_fences(raw) == '{"a": 1}'


class TestGenerateJson:
    def _client_returning(self, text: str) -> GeminiClient:
        """Return a non-dry-run client whose API call returns `text`."""
        with patch("shark_teeth.gemini_client.genai.Client") as MockClient:
            mock_response = MagicMock()
            mock_response.text = text
            MockClient.return_value.models.generate_content.return_value = mock_response
            client = GeminiClient(dry_run=False, rpm_limit=10000)
            client._client = MockClient.return_value
            return client

    def test_parses_valid_json(self):
        client = self._client_returning('{"species": "Carcharodon carcharias"}')
        result = client.generate_json("prompt")
        assert result == {"species": "Carcharodon carcharias"}

    def test_returns_empty_dict_on_bad_json(self):
        client = self._client_returning("this is not json at all")
        result = client.generate_json("prompt")
        assert result == {}

    def test_strips_fences_before_parsing(self):
        client = self._client_returning('```json\n{"x": 1}\n```')
        result = client.generate_json("prompt")
        assert result == {"x": 1}


class TestBackoff:
    # Use a plain Exception with the rate-limit keyword so we don't depend
    # on the internal APIError constructor signature in google-genai.
    _RATE_LIMIT_EXC = Exception("RESOURCE_EXHAUSTED quota exceeded")

    def test_retries_on_rate_limit_and_succeeds(self):
        call_count = 0

        def flaky_generate(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise self._RATE_LIMIT_EXC
            mock = MagicMock()
            mock.text = '{"ok": true}'
            return mock

        with patch("shark_teeth.gemini_client.genai.Client") as MockClient:
            with patch("shark_teeth.gemini_client.time.sleep"):
                MockClient.return_value.models.generate_content.side_effect = (
                    flaky_generate
                )
                client = GeminiClient(dry_run=False, rpm_limit=10000)
                client._client = MockClient.return_value
                result = client.generate("prompt")
                assert result == '{"ok": true}'
                assert call_count == 3

    def test_raises_after_max_retries(self):
        with patch("shark_teeth.gemini_client.genai.Client") as MockClient:
            with patch("shark_teeth.gemini_client.time.sleep"):
                MockClient.return_value.models.generate_content.side_effect = (
                    self._RATE_LIMIT_EXC
                )
                client = GeminiClient(dry_run=False, rpm_limit=10000)
                client._client = MockClient.return_value
                with pytest.raises(RuntimeError, match="Max retries exceeded"):
                    client.generate("prompt")
