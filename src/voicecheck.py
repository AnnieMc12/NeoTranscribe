"""A second opinion on who is talking, from a small model on this computer.

Mistral does the transcribing and labels the speakers. This listens to each
line again with a 26 MB voice-recognition model and marks the ones that sound
like somebody else. It never changes a label: two machines disagreeing is a
reason for a person to listen, not proof of which one is right.

It needs no graphics card. A three-hour recording takes a few minutes.

The model is WeSpeaker's ResNet34-LM, trained on VoxCeleb (CC BY 4.0), in the
ONNX form published by the sherpa-onnx project. A copy comes with NeoTranscribe,
in models/.
"""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterator

import requests

from . import audio, voices
from .api_client import Cancelled
from .config import models_dir
from .transcript import STRANGER, Transcript

MODEL_NAME = "wespeaker_en_voxceleb_resnet34_LM.onnx"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speaker-recongition-models/" + MODEL_NAME)   # their spelling
MODEL_SHA256 = "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b"

BUNDLED_MODEL = Path(__file__).resolve().parent.parent / "models" / MODEL_NAME

RATE = 16000
CHECK_SECONDS = 1.5    # shorter than this, there isn't enough voice to judge
LEARN_SECONDS = 3.0    # lines this long are used to learn what someone sounds like
LONGEST_SECONDS = 15.0

# How much more like someone else a line has to sound, on a scale where the
# same person usually scores 0.85 and two different people 0.1 to 0.4
MARGIN = 0.10
# Less like everyone than this, and it's probably nobody we know
STRANGER_BELOW = 0.30


class CheckError(Exception):
    """The voice check can't run. The transcript itself is unaffected."""


def _model_path(progress: Callable[[str], None]) -> Path:
    """The model file: the copy that came with the app, or else a download."""
    if BUNDLED_MODEL.is_file():
        return BUNDLED_MODEL
    path = models_dir() / MODEL_NAME
    if path.is_file():
        return path
    progress("Fetching the voice model (26 MB, only this once)...")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    handle, partial = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(handle, "wb") as f, \
                requests.get(MODEL_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            for block in response.iter_content(1 << 16):
                digest.update(block)
                f.write(block)
        if digest.hexdigest() != MODEL_SHA256:
            raise CheckError("The voice model didn't download properly. Try again.")
        os.replace(partial, path)
    except requests.exceptions.RequestException as e:
        raise CheckError(f"Couldn't download the voice model ({type(e).__name__}).") from e
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    return path


def load_model(progress: Callable[[str], None] = lambda message: None):
    """Return a function that turns speech into a voiceprint."""
    try:
        import kaldi_native_fbank as fbank
        import numpy as np
        import onnxruntime
    except ImportError as e:
        raise CheckError(
            f"The voice check needs {e.name}. Run: pip install -r requirements.txt") from e
    session = onnxruntime.InferenceSession(
        str(_model_path(progress)), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def voiceprint(samples):
        options = fbank.FbankOptions()
        options.frame_opts.dither = 0
        options.frame_opts.window_type = "hamming"
        options.mel_opts.num_bins = 80
        features = fbank.OnlineFbank(options)
        features.accept_waveform(RATE, samples.tolist())
        features.input_finished()
        frames = np.stack([features.get_frame(i)
                           for i in range(features.num_frames_ready)]).astype(np.float32)
        frames -= frames.mean(axis=0)
        return session.run(None, {input_name: frames[None]})[0][0]

    return voiceprint


def _decode(path: str) -> subprocess.Popen:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "s16le",
         "-ac", "1", "-ar", str(RATE), "-"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=flags)


def _stretches(path: str, spans: list[tuple[float, float]]) -> Iterator:
    """Yield the samples for each span, which must be in order of start.

    Reads the recording once from front to back and keeps only what the next
    span still needs, so length doesn't matter.
    """
    import numpy as np

    process = _decode(path)
    held, held_from, finished = b"", 0, False      # held_from is in samples
    try:
        for start, end in spans:
            first, last = int(start * RATE), int(end * RATE)
            while not finished and held_from + len(held) // 2 < last:
                block = process.stdout.read(RATE * 2 * 10)
                finished = not block
                held += block
                if held_from < first:
                    drop = min(first - held_from, len(held) // 2)
                    held, held_from = held[drop * 2:], held_from + drop
            begin = max(first - held_from, 0) * 2
            stop = max(last - held_from, 0) * 2
            yield np.frombuffer(held[begin:stop], np.int16).astype(np.float32)
    finally:
        process.kill()
        process.stdout.close()
        process.wait()


def _unit(vector):
    import numpy as np
    length = float(np.linalg.norm(vector))
    return vector / length if length else vector


def check(
    path: str,
    transcript: Transcript,
    group: voices.VoiceGroup | None = None,
    model=None,
    progress: Callable[[str], None] = lambda message: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> int:
    """Mark the lines that sound like someone else; return how many.

    A marked line's `doubt` is the speaker ID it sounds like, or STRANGER.
    """
    model = model or load_model(progress)     # says so nicely if numpy's missing
    import numpy as np

    lines = [s for s in transcript.segments if s.end - s.start >= CHECK_SECONDS]
    spans = [(s.start, min(s.end, s.start + LONGEST_SECONDS)) for s in lines]
    prints = []
    for i, samples in enumerate(_stretches(path, spans)):
        if cancelled():
            raise Cancelled()
        if i % 50 == 0:
            progress(f"Double-checking voices: {100 * i // len(lines)}%")
        enough = len(samples) >= CHECK_SECONDS * RATE * 0.9
        prints.append(_unit(model(samples)) if enough else None)

    # Start from the saved clip of each person, or failing that from the lines
    # they were given, then refine using every longer line that sounds like them.
    learning = [(s, p) for s, p in zip(lines, prints)
                if p is not None and s.end - s.start >= LEARN_SECONDS]
    known = {}
    for who in transcript.speaker_map:
        # The label is their name if Mistral was sent their clip. If they've
        # been named since, go by that.
        clip = group and (group.clips.get(who)
                          or group.clips.get(transcript.get_display_name(who)))
        if clip:
            known[who] = _unit(model(_clip_samples(clip)))
        else:
            theirs = [p for s, p in learning if s.speaker_id == who]
            if theirs:
                known[who] = _unit(np.mean(theirs, axis=0))
    if len(known) < 2:
        return 0
    for _ in range(2):
        sounds_like = {who: [] for who in known}
        for _, p in learning:
            best = max(known, key=lambda w: float(p @ known[w]))
            if float(p @ known[best]) > 0.5:
                sounds_like[best].append(p)
        for who, theirs in sounds_like.items():
            if len(theirs) >= 3:
                known[who] = _unit(np.mean(theirs, axis=0))

    marked = 0
    for line, p in zip(lines, prints):
        line.doubt = ""
        if p is None or line.speaker_id not in known:
            continue
        scores = {who: float(p @ known[who]) for who in known}
        best = max(scores, key=scores.get)
        if scores[best] < STRANGER_BELOW:
            line.doubt = STRANGER
        elif best != line.speaker_id and scores[best] - scores[line.speaker_id] > MARGIN:
            line.doubt = best
        marked += bool(line.doubt)
    return marked


def _clip_samples(clip: bytes):
    handle, name = tempfile.mkstemp(prefix="neotranscribe_")
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(clip)
        return next(_stretches(name, [(0.0, audio.duration(name))]))
    finally:
        os.unlink(name)
