"""A finished transcript, and the ways to write it down."""

import re
from dataclasses import dataclass, field

UNKNOWN = "unknown"

# How often the readable version marks the time
MARKER_SECONDS = 15 * 60


@dataclass
class Segment:
    """A stretch of speech by one person."""

    text: str
    start: float
    end: float
    speaker_id: str


@dataclass
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    speaker_map: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_segments(cls, raw: list[dict]) -> "Transcript":
        segments = sorted((
            Segment(
                text=(s.get("text") or "").strip(),
                start=s.get("start") or 0.0,
                end=s.get("end") or 0.0,
                speaker_id=s.get("speaker_id") or UNKNOWN,
            )
            for s in raw if (s.get("text") or "").strip()
        ), key=lambda s: s.start)
        names = {s.speaker_id: _display_name(s.speaker_id) for s in segments}
        return cls(segments=segments, speaker_map=names)

    def as_dicts(self) -> list[dict]:
        return [vars(s).copy() for s in self.segments]

    def get_speaker_ids(self) -> list[str]:
        """Speaker IDs, with speaker_10 after speaker_9."""
        def order(sid):
            return [int(p) if p.isdigit() else p.casefold()
                    for p in re.split(r"(\d+)", sid)]
        return sorted(self.speaker_map, key=order)

    def get_display_name(self, speaker_id: str) -> str:
        return self.speaker_map.get(speaker_id) or _display_name(speaker_id)

    def set_display_name(self, speaker_id: str, name: str):
        self.speaker_map[speaker_id] = name

    def names(self) -> list[str]:
        """Everyone's name once, even if two labels were given the same one."""
        return list(dict.fromkeys(
            self.get_display_name(s) for s in self.get_speaker_ids()))

    # ── Writing it out ────────────────────────────────────────────────

    def format_transcript(self) -> str:
        """Every segment on its own timed line."""
        return "\n".join(
            f"[{_clock(s.start)}] {self.get_display_name(s.speaker_id)}: {s.text}"
            for s in self.segments)

    def format_export(self, original_filename: str, export_date: str) -> str:
        return (
            f"TRANSCRIPT: {original_filename}\n"
            f"Date: {export_date}\n"
            f"Speakers: {', '.join(self.names())}\n"
            f"\n---\n\n" + self.format_transcript() + "\n"
        )

    def format_readable(self, title: str) -> str:
        """Markdown for reading: whole turns, with the time now and then."""
        blocks, marker = [], -1
        speaker, words = None, []

        def finish():
            if words:
                blocks.append(f"**{speaker}:** {' '.join(words)}")
                words.clear()

        for s in self.segments:
            quarter = int(s.start // MARKER_SECONDS)
            name = self.get_display_name(s.speaker_id)
            if quarter != marker:
                finish()
                marker = quarter
                h, rest = divmod(quarter * MARKER_SECONDS, 3600)
                blocks.append(f"### [{h}:{rest // 60:02d}:00]")
            elif name != speaker:
                finish()
            speaker = name
            words.append(s.text)
        finish()
        head = f"# {title}\n\n**Speakers:** {', '.join(self.names())}\n\n---\n\n"
        return head + "\n\n".join(blocks) + "\n"


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _display_name(speaker_id: str) -> str:
    """'speaker_1' becomes 'Speaker 1'; a real name is left alone."""
    if speaker_id == UNKNOWN:
        return "Unknown"
    m = re.fullmatch(r"speaker_(\d+)", speaker_id)
    return f"Speaker {m.group(1)}" if m else speaker_id
