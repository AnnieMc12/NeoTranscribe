#!/usr/bin/env python3
"""NeoTranscribe from the command line.

    python cli.py episode.mp3
    python cli.py episode.mp3 --voices "My Podcast" --readable
    python cli.py episode.mp3 --add-voice "My Podcast" Alice 1:23 1:33

A long recording is sent in half-hour pieces, each saved as it comes back.
If something fails partway, run the same command again: it carries on from
there and doesn't pay for the finished pieces twice.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from src import audio, job, voices
from src.api_client import MAX_REFERENCES, MODEL, Cancelled, TranscriptionError
from src.config import get_api_key, voices_dir


def parse_time(text: str) -> float:
    """Read 83, 1:23 or 0:01:23 as seconds."""
    try:
        seconds = 0.0
        for part in text.split(":"):
            seconds = seconds * 60 + float(part)
        return seconds
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' isn't a time like 1:23") from None


def unused(path: Path) -> Path:
    """A path nothing is at yet: 'x.txt', then 'x (2).txt'."""
    candidate, n = path, 2
    while candidate.exists():
        candidate, n = path.with_name(f"{path.stem} ({n}){path.suffix}"), n + 1
    return candidate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with speaker labels, using Mistral Voxtral.")
    parser.add_argument("audio_file", help="the recording")
    parser.add_argument("-o", "--output",
                        help="where to write it (default: beside the recording)")
    parser.add_argument("-k", "--key",
                        help="Mistral API key (default: MISTRAL_API_KEY, or the saved one)")
    parser.add_argument("--voices", metavar="GROUP", default="",
                        help="label speakers using the clips in voices/GROUP")
    parser.add_argument("--check-voices", action="store_true",
                        help="listen again with a small model on this computer, and mark "
                             "with (?) any line that sounds like someone else")
    parser.add_argument("--fresh", action="store_true",
                        help="transcribe it all again, and pay for it again, even if "
                             "it's already done")
    parser.add_argument("--forget", action="store_true",
                        help="don't transcribe; delete the saved pieces of this recording")
    parser.add_argument("--readable", action="store_true",
                        help="write Markdown with whole turns and a time marker every "
                             "15 minutes, instead of one timed line per sentence")
    parser.add_argument("--json", action="store_true",
                        help="also save the segments as JSON")
    parser.add_argument("--model", default=MODEL, help=f"(default: {MODEL})")
    parser.add_argument("--add-voice", nargs=4, metavar=("GROUP", "NAME", "START", "END"),
                        help="don't transcribe; save this stretch as someone's voice clip")
    return parser


def add_voice(recording: str, group: str, name: str, start: str, end: str) -> int:
    piece = audio.Piece(parse_time(start), parse_time(end))
    if not 3 <= piece.end - piece.start <= 15:
        print("A voice clip has to be between 3 and 15 seconds.", file=sys.stderr)
        return 1
    group, name = voices.safe_name(group), voices.safe_name(name)
    if not group or not name:
        print("The group and the person both need a name.", file=sys.stderr)
        return 1
    target = voices_dir() / group / f"{name}.wav"
    if target.exists():
        print(f"There's already a clip at {target}. Move it first.", file=sys.stderr)
        return 1
    if target.parent.is_dir() and sum(
            p.suffix.lower() in voices.CLIP_EXTENSIONS
            for p in target.parent.iterdir()) >= MAX_REFERENCES:
        print(voices.FULL, file=sys.stderr)
        return 1
    clip = voices.cut_clip(recording, piece)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(clip)
    print(f"Saved {target}")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    path = Path(args.audio_file)
    if not path.is_file():
        print(f"There's no file at {path}", file=sys.stderr)
        return 1
    try:
        if args.add_voice:
            return add_voice(str(path), *args.add_voice)
        if args.forget:
            print("Forgotten." if job.forget(str(path)) else "Nothing was saved.")
            return 0
        key = args.key or get_api_key()
        if not key:
            print("No API key. Use --key, set MISTRAL_API_KEY, or save one in the app.",
                  file=sys.stderr)
            return 1
        group = voices.load_group(args.voices) if args.voices else None
        if (job.was_paid_for(str(path)) and not args.fresh
                and not job.is_finished(str(path), group, args.model)):
            print("Some of this was transcribed before with different voices. "
                  "New voices make it a new job, charged from the start.")
        transcript = job.run(
            str(path), key, group, model=args.model, check_voices=args.check_voices,
            fresh=args.fresh,
            progress=lambda message: print(message, flush=True))
    except (TranscriptionError, audio.AudioError, ValueError,
            argparse.ArgumentTypeError) as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, Cancelled):
        print("\nStopped. Run the same command to carry on.", file=sys.stderr)
        return 130

    if args.output:
        output = Path(args.output)
    else:
        suffix = ".md" if args.readable else ".txt"
        output = unused(path.with_name(f"{path.stem}_transcript{suffix}"))
    if args.readable:
        content = transcript.format_readable(path.stem)
    else:
        content = transcript.format_export(
            path.name, datetime.now().strftime("%Y-%m-%d %H:%M"))
    output.write_text(content, encoding="utf-8")
    print(f"\nSaved {output}")
    if args.json:
        beside = output.with_suffix(".json")
        beside.write_text(json.dumps(transcript.as_dicts(), indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print(f"Saved {beside}")
    if transcript.note:
        print(transcript.note)
        print(*transcript.doubts(), sep="\n")
    print(f"{len(transcript.segments)} segments, speakers: {', '.join(transcript.names())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
