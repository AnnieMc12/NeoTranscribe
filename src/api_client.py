"""Mistral audio transcription, and the ways it goes wrong."""

import base64
import json
import os
import time
from typing import Callable

import requests

API_URL = "https://api.mistral.ai/v1/audio/transcriptions"
MODEL = "voxtral-small-transcribe-3"
TIMEOUT_SECONDS = 900
PRICE_PER_MINUTE = 0.004     # US dollars, at the end of 2026

# Waits between tries when the service is busy or the connection drops
RETRY_WAITS = (5, 15, 30, 60, 90, 120)
MAX_WAIT_SECONDS = 180

MAX_REFERENCES = 8

NO_CREDIT = (
    "Mistral turned the request down because the account has no API credit. "
    "Free accounts lost API access in November 2026. Add credit or turn on "
    "pay-as-you-go at https://admin.mistral.ai, then run this again. Anything "
    "already transcribed is saved and won't be charged twice."
)


class TranscriptionError(Exception):
    """The request failed, and trying again won't help."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class Cancelled(Exception):
    """The user stopped the job."""


def _sleep(seconds: float, cancelled: Callable[[], bool]) -> None:
    """Wait, but notice a cancel within half a second."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        if cancelled():
            raise Cancelled()
        time.sleep(min(0.5, left))


def _retry_after(response) -> float | None:
    try:
        return max(0.0, float(response.headers.get("Retry-After", "")))
    except ValueError:
        return None


def _describe(response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    message = body.get("message") or body.get("detail") or body
    return message if isinstance(message, str) else json.dumps(message)[:300]


def transcribe(
    path: str,
    api_key: str,
    model: str = MODEL,
    references: dict[str, bytes] | None = None,
    vocabulary: list[str] | None = None,
    progress: Callable[[str], None] = lambda message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict:
    """Transcribe one file with speaker labels; return Mistral's response.

    references: name -> a few seconds of that person's voice. Whoever
        matches comes back labelled with that name.
    vocabulary: names and terms the recording is likely to contain.

    A busy service or a dropped connection is retried. Raises
    TranscriptionError when retrying is pointless, Cancelled when stopped.
    """
    fields = [
        ("model", model),
        ("diarize", "true"),
        ("timestamp_granularities", "segment"),
    ]
    if references:
        clips = {
            name: base64.b64encode(clip).decode("ascii")
            for name, clip in list(references.items())[:MAX_REFERENCES]
        }
        fields.append(("speaker_references", json.dumps(clips)))
    fields += [("context_bias", term) for term in vocabulary or []]

    for attempt in range(len(RETRY_WAITS) + 1):
        if cancelled():
            raise Cancelled()
        wait, status = None, None
        try:
            with open(path, "rb") as audio:
                response = requests.post(
                    API_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=fields,
                    files={"file": (os.path.basename(path), audio)},
                    timeout=TIMEOUT_SECONDS,
                )
        except requests.exceptions.RequestException as e:
            problem = f"Couldn't reach Mistral ({type(e).__name__})"
        else:
            status = response.status_code
            if status == 200:
                return response.json()
            if status == 401:
                raise TranscriptionError(
                    "Mistral didn't accept the API key. Check it in Settings.", 401)
            if status == 402:
                raise TranscriptionError(NO_CREDIT, 402)
            if status != 429 and status < 500:
                raise TranscriptionError(
                    f"Mistral refused the request ({status}): {_describe(response)}",
                    status)
            problem = ("Mistral is rate-limiting" if status == 429
                       else f"Mistral had a server error ({status})")
            wait = _retry_after(response)

        if attempt == len(RETRY_WAITS):
            raise TranscriptionError(
                f"{problem}, and still was after {attempt} retries. Run it again "
                "later; anything already transcribed is saved.", status)
        wait = min(RETRY_WAITS[attempt] if wait is None else wait, MAX_WAIT_SECONDS)
        progress(f"{problem}. Trying again in {wait:.0f}s "
                 f"({attempt + 1} of {len(RETRY_WAITS)})...")
        _sleep(wait, cancelled)
    raise AssertionError("unreachable")
