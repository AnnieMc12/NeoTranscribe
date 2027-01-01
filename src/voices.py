"""Remembering what people sound like.

A voice group is a folder in voices/ named for a show or a table. Each person
is one short clip named after them, and an optional vocabulary.txt holds the
names and terms that keep getting misheard, one per line:

    voices/
        My Podcast/
            Alice.wav
            Bob.wav
            vocabulary.txt

Clips stay on this computer except when sent to Mistral along with a
recording. The folder is left out of git: these are other people's voices.
"""

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import audio
from .api_client import MAX_REFERENCES
from .config import voices_dir

CLIP_EXTENSIONS = {".wav", ".mp3", ".flac", ".opus"}
VOCABULARY = "vocabulary.txt"

# Mistral wants 3 to 15 seconds. Leave a little room at both ends.
CLIP_MIN, CLIP_MAX = 3.5, 14.0

# When a clip has to be pieced together, nothing shorter than this goes in
SHORTEST_BIT = 0.8

FULL = (f"A group holds {MAX_REFERENCES} voices, which is as many as Mistral takes. "
        "Move one out of its folder, or start another group.")


@dataclass
class VoiceGroup:
    name: str = ""
    clips: dict[str, bytes] = field(default_factory=dict)
    vocabulary: list[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for name, clip in sorted(self.clips.items()):
            digest.update(name.encode("utf-8") + b"\0" + clip)
        digest.update("\n".join(self.vocabulary).encode("utf-8"))
        return digest.hexdigest()


def safe_name(name: str) -> str:
    """Make a person's or group's name usable as a filename."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip(" .")


def list_groups() -> list[str]:
    root = voices_dir()
    if not root.is_dir():
        return []
    return sorted((p.name for p in root.iterdir() if p.is_dir()), key=str.casefold)


def load_group(name: str) -> VoiceGroup:
    """Load a group's clips. Raises ValueError with a readable reason."""
    folder = voices_dir() / name
    if not name or not folder.is_dir():
        raise ValueError(f"There's no voice group called '{name}'.")
    group = VoiceGroup(name=name)
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in CLIP_EXTENSIONS:
            continue
        seconds = audio.duration(str(path))
        if not 3.0 <= seconds <= 15.0:
            raise ValueError(
                f"{path.name} is {seconds:.1f} seconds long. "
                "Voice clips have to be between 3 and 15.")
        group.clips[path.stem] = path.read_bytes()
    if len(group.clips) > MAX_REFERENCES:
        raise ValueError(
            f"'{name}' has {len(group.clips)} voices. Mistral takes {MAX_REFERENCES} at most.")
    words = folder / VOCABULARY
    if words.is_file():
        lines = words.read_text(encoding="utf-8-sig").splitlines()
        group.vocabulary = [w.strip() for w in lines if w.strip()]
    return group


def _clean_turns(segments: list[dict], speaker: str) -> list[audio.Piece]:
    """Every stretch where this person talks and nobody else does."""
    turns: list[list] = []
    for seg in sorted(segments, key=lambda s: s.get("start") or 0.0):
        start, end = seg.get("start") or 0.0, seg.get("end") or 0.0
        who, text = seg.get("speaker_id"), (seg.get("text") or "")
        if seg.get("doubt"):
            who = None      # still talking, but we can't swear to who
        if end <= start:
            continue
        if turns and turns[-1][2] == who and start - turns[-1][1] < 0.6:
            turns[-1][1] = max(turns[-1][1], end)
            turns[-1][3] += len(text.split())
        else:
            turns.append([start, end, who, len(text.split())])

    clean = []
    for i, (start, end, who, words) in enumerate(turns):
        if who != speaker:
            continue
        # Someone talking over the clip would muddy it
        if any(t[0] < end and t[1] > start for j, t in enumerate(turns) if j != i):
            continue
        if words / (end - start) >= 1.2:        # or else it's mostly silence
            clean.append(audio.Piece(start, end))
    return clean


def best_stretch(segments: list[dict], speaker: str) -> audio.Piece | None:
    """The longest stretch where one person talks without interruption."""
    best = None
    for turn in _clean_turns(segments, speaker):
        turn = audio.Piece(turn.start, min(turn.end, turn.start + CLIP_MAX))
        length = turn.end - turn.start
        if length >= CLIP_MIN and (best is None or length > best.end - best.start):
            best = turn
    return best


def short_stretches(segments: list[dict], speaker: str) -> list[audio.Piece]:
    """Several short stretches of someone who never talks for long.

    Longest first until there's enough for a clip, then back in order of time.
    Empty if it never adds up to enough.
    """
    chosen, total = [], 0.0
    turns = _clean_turns(segments, speaker)
    for turn in sorted(turns, key=lambda t: t.start - t.end):
        length = turn.end - turn.start
        if length < SHORTEST_BIT or total >= CLIP_MIN:
            break
        chosen.append(turn)
        total += length
    return sorted(chosen, key=lambda t: t.start) if total >= CLIP_MIN else []


def cut_clip(recording: str, piece: audio.Piece | list[audio.Piece]) -> bytes:
    """Lift a few seconds out of a recording as a voice clip."""
    handle, path = tempfile.mkstemp(suffix=".wav", prefix="neotranscribe_")
    os.close(handle)
    try:
        if isinstance(piece, list):
            audio.join(recording, piece, path)
        else:
            audio.cut(recording, piece, path, lossless=True)
        return Path(path).read_bytes()
    finally:
        os.unlink(path)


def remember(recording: str, segments: list[dict], names: dict[str, str],
             group: str) -> tuple[list[str], list[str]]:
    """Save a clip of each named speaker.

    names: speaker ID -> the name to save them under.
    Returns (saved, skipped). A voice that's already saved is left alone,
    since a clip someone picked by hand beats one picked here; so is anyone
    who never speaks long enough to get a clean clip, and anyone past the
    eighth voice, since a group with nine in it can't be used at all.
    """
    group = safe_name(group)
    if not group:
        raise ValueError("The voice group needs a name.")
    folder = voices_dir() / group
    folder.mkdir(parents=True, exist_ok=True)
    have = {p.stem.casefold() for p in folder.iterdir()
            if p.suffix.lower() in CLIP_EXTENSIONS}
    saved, skipped = [], []
    for speaker, name in names.items():
        name = safe_name(name)
        piece = best_stretch(segments, speaker) if name else None
        if (not name or name.casefold() in have or piece is None
                or len(have) >= MAX_REFERENCES):
            skipped.append(name or speaker)
            continue
        (folder / f"{name}.wav").write_bytes(cut_clip(recording, piece))
        have.add(name.casefold())
        saved.append(name)
    return saved, skipped
