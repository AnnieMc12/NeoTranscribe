"""Transcribes one recording from start to finish.

Used by the window and the command line alike, so they can't drift apart.

Two things matter on a long recording. Every piece is saved the moment it
comes back, so a failure on the last one doesn't cost the rest. And each
piece is transcribed separately, which means "speaker_1" in one is not
"speaker_1" in the next — so a clip of everyone heard so far goes along with
each new piece, and people keep the same label all the way through.
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from . import audio, voicecheck, voices
from .api_client import MAX_REFERENCES, MODEL, Cancelled, transcribe
from .config import jobs_dir
from .transcript import Transcript


def _job_folder(path: str, model: str, group: voices.VoiceGroup) -> Path:
    """One folder per recording and set of options."""
    info = os.stat(path)
    key = json.dumps([
        2, os.path.basename(path), info.st_size, int(info.st_mtime), model,
        group.fingerprint(), audio.CHUNK_SECONDS,
    ])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    stem = voices.safe_name(Path(path).stem)[:60] or "recording"
    return jobs_dir() / f"{stem}-{digest}"


def _load(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save(path: Path, data) -> None:
    """Write whole or not at all: half a file would look like a finished one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(partial, path)


class _Cast:
    """Who has been heard so far, and what each one sounds like."""

    def __init__(self, recording: str, group: voices.VoiceGroup):
        self.recording = recording
        self.named = dict(group.clips)
        self.unnamed: dict[str, bytes] = {}    # our label -> clip
        self.count = 0

    def references(self) -> dict[str, bytes]:
        # Our own labels go out as "known_1": Mistral calls strangers
        # "speaker_1", and the two must not be confused.
        clips = dict(self.named)
        for label, clip in self.unnamed.items():
            clips[label.replace("speaker_", "known_")] = clip
        return dict(list(clips.items())[:MAX_REFERENCES])

    def relabel(self, segments: list[dict], sent: set[str]) -> None:
        """Turn this piece's labels into ones that hold for the whole job."""
        labels: dict = {None: None}
        for seg in segments:
            who = seg.get("speaker_id")
            if who not in labels:
                if who in sent and who in self.named:
                    labels[who] = who
                elif who in sent:
                    labels[who] = who.replace("known_", "speaker_")
                else:
                    self.count += 1
                    labels[who] = f"speaker_{self.count}"
            seg["speaker_id"] = labels[who]

    def learn(self, segments: list[dict]) -> None:
        """Take a clip of anyone new. Segment times are recording times."""
        for who in dict.fromkeys(s.get("speaker_id") for s in segments):
            if who is None or who in self.named or who in self.unnamed:
                continue
            if who.startswith("speaker_"):
                self.count = max(self.count, int(who.split("_")[1]))
            if len(self.named) + len(self.unnamed) >= MAX_REFERENCES:
                continue
            piece = voices.best_stretch(segments, who)
            if piece:
                self.unnamed[who] = voices.cut_clip(self.recording, piece)


def run(
    path: str,
    api_key: str,
    group: voices.VoiceGroup | None = None,
    model: str = MODEL,
    check_voices: bool = False,
    progress: Callable[[str], None] = lambda message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> Transcript:
    """Transcribe a recording, picking up where an earlier try left off.

    check_voices: listen again with a small model on this computer, and mark
        the lines that sound like someone else. Since finished pieces are
        saved, this can be switched on later without paying again.
    """
    if Path(path).suffix.lower() not in audio.SUPPORTED_EXTENSIONS:
        raise audio.AudioError(f"Can't read {Path(path).suffix or 'this kind of'} files.")
    group = group or voices.VoiceGroup()
    folder = _job_folder(path, model, group)
    progress("Reading the recording...")

    planned = _load(folder / "plan.json")
    if planned:
        pieces = [audio.Piece(*p) for p in planned]
    else:
        pieces = audio.plan(path)
        _save(folder / "plan.json", [[p.start, p.end] for p in pieces])

    cast = _Cast(path, group)
    everything: list[dict] = []
    total = len(pieces)
    temp = tempfile.mkdtemp(prefix="neotranscribe_")
    try:
        for n, piece in enumerate(pieces, 1):
            if cancelled():
                raise Cancelled()
            part = f"part {n} of {total}" if total > 1 else "the recording"
            saved = folder / f"part_{n:03d}.json"
            segments = _load(saved)
            if segments is not None:
                progress(f"Already have {part}.")
            else:
                progress(f"Transcribing {part}...")
                clip = os.path.join(temp, f"part_{n:03d}.mp3")
                audio.cut(path, piece, clip)
                references = cast.references()
                response = transcribe(
                    clip, api_key, model=model, references=references,
                    vocabulary=group.vocabulary,
                    progress=lambda m, p=part: progress(f"{p.capitalize()}: {m}"),
                    cancelled=cancelled)
                os.unlink(clip)
                segments = _segments(response, piece)
                cast.relabel(segments, set(references))
                _save(saved, segments)
            if n < total:
                cast.learn(segments)
            everything += segments
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    transcript = Transcript.from_segments(everything)
    if check_voices:
        try:
            marked = voicecheck.check(path, transcript, group,
                                      progress=progress, cancelled=cancelled)
        except voicecheck.CheckError as e:
            # The transcript is good without it. Don't hold it back.
            transcript.note = f"The voice check didn't run. {e}"
        else:
            transcript.note = (
                f"The voice check marked {marked} line{'' if marked == 1 else 's'} with (?)."
                if marked else "The voice check found nothing to question.")
    return transcript


def _segments(response: dict, piece: audio.Piece) -> list[dict]:
    """The useful parts of a response, timed from the recording's start."""
    segments = []
    for seg in response.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if text:
            segments.append({
                "text": text,
                "start": round((seg.get("start") or 0.0) + piece.start, 3),
                "end": round((seg.get("end") or 0.0) + piece.start, 3),
                "speaker_id": seg.get("speaker_id"),
            })
    if not segments and (response.get("text") or "").strip():
        # No segments came back, but the words did. Don't lose them.
        segments.append({
            "text": response["text"].strip(), "start": piece.start,
            "end": piece.end, "speaker_id": None,
        })
    return segments
