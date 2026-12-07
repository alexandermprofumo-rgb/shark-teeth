"""Calls the Gemini API with exponential backoff, rate limiting and a dry-run mode.

Models (free tier only):
  FLASH      – gemini-2.5-flash   (vision + structured extraction)
  FLASH_LITE – gemini-2.5-flash-lite (cheap classification / routing)
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

load_dotenv()

log = logging.getLogger(__name__)

FLASH = "gemini-2.5-flash"
FLASH_LITE = "gemini-2.5-flash-lite"

_RETRY_STATUSES = {"429", "RESOURCE_EXHAUSTED", "RATE_LIMIT", "503", "UNAVAILABLE"}
_DAILY_QUOTA_MARKER = "GENERATEREQUESTSPERDAYPERPROJECTPERMODEL"
_BACKOFF_SEQUENCE = (2, 5, 15, 30, 60)

# Network-level errors that are always transient and safe to retry
_TRANSIENT_NETWORK_ERRORS = (
    httpx.ReadError,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    httpx.TimeoutException,
)

# When a model exhausts its daily free-tier quota, fall back to this model.
_DAILY_QUOTA_FALLBACK: dict[str, str] = {FLASH_LITE: FLASH}


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(s in msg for s in _RETRY_STATUSES)


def _is_daily_quota(exc: Exception) -> bool:
    """True when the error is the per-day free-tier hard cap (not per-minute throttle)."""
    return _DAILY_QUOTA_MARKER in str(exc).upper()


class GeminiClient:
    """
    Thin wrapper around google-genai with:
      - exponential backoff on 429 / RESOURCE_EXHAUSTED
      - configurable RPM rate limiter
      - dry-run mode (no generation calls; token count estimated locally)
    """

    def __init__(
        self,
        dry_run: bool = False,
        rpm_limit: float = 10.0,
    ) -> None:
        self.dry_run = dry_run
        self._min_interval = 60.0 / rpm_limit
        self._last_call_ts: float = 0.0
        self._rate_lock = threading.Lock()
        self._api_client: genai.Client | None = (
            None  # lazy, avoids key requirement in tests
        )

    @property
    def _client(self) -> genai.Client:
        if self._api_client is None:
            self._api_client = genai.Client()
        return self._api_client

    @_client.setter
    def _client(self, value: genai.Client) -> None:
        self._api_client = value

    def _rate_limit(self) -> None:
        # Ticket approach: claim the next available slot under the lock, then
        # sleep outside it so other threads can claim their own slots concurrently.
        with self._rate_lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_call_ts)
            if wait > 0:
                self._last_call_ts = now + wait  # pre-reserve this slot
            else:
                wait = 0.0
                self._last_call_ts = now
        if wait > 0:
            log.debug("Rate limiter: sleeping %.2fs", wait)
            time.sleep(wait)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough local estimate: 4 chars ≈ 1 token."""
        return max(1, len(text) // 4)

    @staticmethod
    def _strip_fences(text: str) -> str:
        """Remove markdown code fences that some models add despite instructions."""
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()

    # Public interface

    def generate(
        self,
        prompt: str,
        model: str = FLASH,
        system_instruction: str | None = None,
    ) -> str:
        """
        Send a prompt and return the raw text response.

        In dry-run mode, logs the prompt and a token estimate instead of
        calling the API, then returns an empty JSON object string.
        """
        if self.dry_run:
            tokens = self._estimate_tokens(prompt)
            log.info(
                "[dry-run] model=%s  estimated_tokens≈%d\n--- prompt (first 600 chars) ---\n%s\n---",
                model,
                tokens,
                prompt[:600],
            )
            return "{}"

        self._rate_limit()

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        config = (
            genai.types.GenerateContentConfig(**config_kwargs)
            if config_kwargs
            else None
        )

        last_exc: Exception | None = None
        for attempt, backoff in enumerate((*_BACKOFF_SEQUENCE, None)):
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                self._last_call_ts = time.monotonic()
                return response.text or ""
            except (genai_errors.ClientError, genai_errors.ServerError) as exc:
                last_exc = exc
                if _is_daily_quota(exc):
                    if model in _DAILY_QUOTA_FALLBACK:
                        fallback = _DAILY_QUOTA_FALLBACK[model]
                        log.warning(
                            "Daily quota exhausted for %s — falling back to %s",
                            model,
                            fallback,
                        )
                        return self.generate(
                            prompt,
                            model=fallback,
                            system_instruction=system_instruction,
                        )
                    raise RuntimeError(
                        f"Daily quota exhausted for {model} (no fallback available)"
                    ) from exc
                if _is_rate_limit(exc):
                    if backoff is not None:
                        log.warning(
                            "Rate-limited (attempt %d/%d); retrying in %ds",
                            attempt + 1,
                            len(_BACKOFF_SEQUENCE) + 1,
                            backoff,
                        )
                        time.sleep(backoff)
                        continue
                    break  # retries exhausted -> fall through to RuntimeError
                raise
            except _TRANSIENT_NETWORK_ERRORS as exc:
                last_exc = exc
                if backoff is not None:
                    log.warning(
                        "Network error (attempt %d/%d); retrying in %ds: %s",
                        attempt + 1,
                        len(_BACKOFF_SEQUENCE) + 1,
                        backoff,
                        exc,
                    )
                    time.sleep(backoff)
                    continue
                break  # retries exhausted -> fall through to RuntimeError
            except Exception as exc:
                # Catch-all for unexpected SDK errors that may carry rate-limit signals
                last_exc = exc
                if _is_rate_limit(exc):
                    if backoff is not None:
                        log.warning(
                            "Rate-limited (generic, attempt %d); retrying in %ds",
                            attempt + 1,
                            backoff,
                        )
                        time.sleep(backoff)
                        continue
                    break  # retries exhausted -> fall through to RuntimeError
                raise

        if model in _DAILY_QUOTA_FALLBACK:
            fallback = _DAILY_QUOTA_FALLBACK[model]
            log.warning(
                "%s persistently unavailable after retries — falling back to %s",
                model,
                fallback,
            )
            return self.generate(
                prompt, model=fallback, system_instruction=system_instruction
            )
        raise RuntimeError(
            "Max retries exceeded after rate-limit backoff"
        ) from last_exc

    def generate_with_images(
        self,
        prompt: str,
        images: list[tuple[bytes, str]],
        model: str = FLASH,
        system_instruction: str | None = None,
    ) -> str:
        """
        Like generate(), but includes one or more images in the request.

        Parameters
        ----------
        images: List of (image_bytes, mime_type) tuples.
                mime_type examples: "image/jpeg", "image/png"

        In dry-run mode, estimates ~258 tokens per image (Gemini Flash rate)
        and logs without calling the API.
        """
        if self.dry_run:
            text_tokens = self._estimate_tokens(prompt)
            img_tokens = 258 * len(images)
            log.info(
                "[dry-run] model=%s  estimated_tokens≈%d (text=%d + %d imgs×258)\n"
                "--- prompt ---\n%s\n---",
                model,
                text_tokens + img_tokens,
                text_tokens,
                len(images),
                prompt[:400],
            )
            return "[]"

        self._rate_limit()

        # In google-genai, text goes in contents as a plain string;
        # images are typed Part objects.
        parts: list[Any] = [prompt]
        for img_bytes, mime_type in images:
            parts.append(
                genai.types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
            )

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        config = (
            genai.types.GenerateContentConfig(**config_kwargs)
            if config_kwargs
            else None
        )

        last_exc: Exception | None = None
        for attempt, backoff in enumerate((*_BACKOFF_SEQUENCE, None)):
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=parts,
                    config=config,
                )
                self._last_call_ts = time.monotonic()
                return response.text or ""
            except (genai_errors.ClientError, genai_errors.ServerError) as exc:
                last_exc = exc
                if _is_daily_quota(exc):
                    if model in _DAILY_QUOTA_FALLBACK:
                        fallback = _DAILY_QUOTA_FALLBACK[model]
                        log.warning(
                            "Daily quota exhausted for %s — falling back to %s",
                            model,
                            fallback,
                        )
                        return self.generate_with_images(
                            prompt,
                            images,
                            model=fallback,
                            system_instruction=system_instruction,
                        )
                    raise RuntimeError(
                        f"Daily quota exhausted for {model} (no fallback available)"
                    ) from exc
                if _is_rate_limit(exc):
                    if backoff is not None:
                        log.warning(
                            "Rate-limited (attempt %d/%d); retrying in %ds",
                            attempt + 1,
                            len(_BACKOFF_SEQUENCE) + 1,
                            backoff,
                        )
                        time.sleep(backoff)
                        continue
                    break
                raise
            except _TRANSIENT_NETWORK_ERRORS as exc:
                last_exc = exc
                if backoff is not None:
                    log.warning(
                        "Network error (attempt %d/%d); retrying in %ds: %s",
                        attempt + 1,
                        len(_BACKOFF_SEQUENCE) + 1,
                        backoff,
                        exc,
                    )
                    time.sleep(backoff)
                    continue
                break  # retries exhausted -> fall through to RuntimeError
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit(exc):
                    if backoff is not None:
                        log.warning(
                            "Rate-limited (generic, attempt %d); retrying in %ds",
                            attempt + 1,
                            backoff,
                        )
                        time.sleep(backoff)
                        continue
                    break
                raise

        if model in _DAILY_QUOTA_FALLBACK:
            fallback = _DAILY_QUOTA_FALLBACK[model]
            log.warning(
                "%s persistently unavailable after retries — falling back to %s",
                model,
                fallback,
            )
            return self.generate_with_images(
                prompt, images, model=fallback, system_instruction=system_instruction
            )
        raise RuntimeError(
            "Max retries exceeded after rate-limit backoff"
        ) from last_exc

    def generate_json_with_images(
        self,
        prompt: str,
        images: list[tuple[bytes, str]],
        model: str = FLASH,
        system_instruction: str | None = None,
    ) -> dict | list:
        """Like generate_with_images(), but parses and returns JSON."""
        text = self.generate_with_images(
            prompt, images, model=model, system_instruction=system_instruction
        )
        text = self._strip_fences(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            log.error("JSON parse failed (multimodal). Raw (first 300): %s", text[:300])
            return []

    def generate_json(
        self,
        prompt: str,
        model: str = FLASH,
        system_instruction: str | None = None,
    ) -> dict:
        """
        Like generate(), but strips code fences and parses JSON.
        Returns an empty dict on parse failure (logs an error).
        """
        text = self.generate(prompt, model=model, system_instruction=system_instruction)
        text = self._strip_fences(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            log.error(
                "JSON parse failed. Raw response (first 300 chars): %s", text[:300]
            )
            return {}
