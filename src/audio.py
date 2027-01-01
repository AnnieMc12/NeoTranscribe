"""Everything that touches the audio itself, by way of ffmpeg.

Nothing here loads a recording into memory: a three-hour MP3 is two
gigabytes once decoded, and that used to kill the app on long sessions.
"""

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

# Video is fine too: only its sound is used.
SUPPORTED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".m4b", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".mp4", ".mkv", ".mov", ".webm",
}

# Longest stretch sent in one request. Mistral caps a request by how much
# audio fits in the model's context, not by file size, so this is a length.
CHUNK_SECONDS = 30 * 60

# A recording only a little over the limit isn't worth cutting.
SINGLE_REQUEST_SECONDS = 40 * 60

# How far from the half-hour mark to look for a pause to cut in
CUT_SEARCH_SECONDS = 60


class AudioError(Exception):
    """The audio could not be read or cut."""


@dataclass(frozen=True)
class Piece:
    """One stretch of a recording, in seconds from its start."""

    start: float
    end: float


def _run(tool: str, *args: str) -> subprocess.CompletedProcess:
    if shutil.which(tool) is None:
        raise AudioError(
            f"{tool} isn't installed, or isn't on the PATH. "
            "Get it from https://ffmpeg.org/download.html"
        )
    # Without this, the windowed app flashes a console for every call
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.run(
        [tool, *args], capture_output=True, text=True, encoding="utf-8",
        errors="replace", stdin=subprocess.DEVNULL, creationflags=flags,
    )


def duration(path: str) -> float:
    """Length of a recording in seconds, from its metadata."""
    result = _run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    )
    try:
        seconds = float(result.stdout.strip())
    except ValueError:
        seconds = 0.0
    if seconds <= 0:
        detail = result.stderr.strip().splitlines()
        raise AudioError(
            "This doesn't look like a playable audio file"
            + (f": {detail[-1]}" if detail else ".")
        )
    return seconds


def cut(path: str, piece: Piece, out_path: str, lossless: bool = False) -> None:
    """Write one stretch out as 16 kHz mono, which is all speech needs."""
    codec = [] if lossless else ["-b:a", "64k"]
    result = _run(
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{piece.start:.3f}", "-t", f"{piece.end - piece.start:.3f}",
        "-i", path, "-vn", "-map_metadata", "-1",
        "-ac", "1", "-ar", "16000", *codec, out_path,
    )
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise AudioError(f"Couldn't cut the audio: {lines[-1] if lines else 'ffmpeg failed'}")


def join(path: str, pieces: list[Piece], out_path: str) -> None:
    """Write several stretches, in order of time, out as one."""
    first, last = pieces[0].start, pieces[-1].end
    wanted = "+".join(f"between(t,{p.start - first:.3f},{p.end - first:.3f})" for p in pieces)
    result = _run(
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{first:.3f}", "-t", f"{last - first:.3f}", "-i", path, "-vn",
        "-map_metadata", "-1", "-ac", "1", "-ar", "16000",
        "-af", f"aselect='{wanted}',asetpts=N/SR/TB", out_path,
    )
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise AudioError(f"Couldn't cut the audio: {lines[-1] if lines else 'ffmpeg failed'}")


def _pauses(path: str, start: float, end: float) -> list[Piece]:
    """Quiet moments between two points."""
    result = _run(
        "ffmpeg", "-v", "info", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
        "-i", path, "-vn", "-af", "silencedetect=noise=-35dB:d=0.3",
        "-f", "null", "-",
    )
    begins = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", result.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", result.stderr)]
    return [Piece(start + max(a, 0.0), start + b) for a, b in zip(begins, ends)]


def plan(path: str, total: float | None = None) -> list[Piece]:
    """Decide where to cut a recording, so no cut lands mid-word."""
    total = duration(path) if total is None else total
    if total <= SINGLE_REQUEST_SECONDS:
        return [Piece(0.0, total)]

    pieces, start = [], 0.0
    while total - start > SINGLE_REQUEST_SECONDS:
        target = start + CHUNK_SECONDS
        pauses = _pauses(path, target - CUT_SEARCH_SECONDS, target + CUT_SEARCH_SECONDS)
        if pauses:
            best = max(pauses, key=lambda p: p.end - p.start)
            target = (best.start + best.end) / 2
        pieces.append(Piece(start, target))
        start = target
    pieces.append(Piece(start, total))
    return pieces
