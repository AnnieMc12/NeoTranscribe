# NeoTranscribe

Turns recordings into transcripts that say who said what. Built for podcasts
and tabletop sessions: several people, hours long. Runs on Windows and Linux,
as a window or from the command line, using Mistral's Voxtral 3.

- **Knows people by voice.** Name everyone once, save their voices, and the
  next recording comes back labelled "Alice" and "Bob" instead of "Speaker 1".
- **Keeps people straight in long recordings.** Anything over 40 minutes is
  sent in half-hour pieces. A clip of each person goes along with every piece,
  so Speaker 2 is the same person at the end as at the start.
- **Doesn't pay twice.** Each piece is saved as it arrives. If something fails
  halfway, start it again and it carries on from there. It asks before doing
  anything that would charge you again for the same recording.
- **Cuts in the pauses**, not in the middle of a word.
- **Double-checks itself.** Tick a box and a small model on your own computer
  listens again, marking with (?) any line that sounds like someone else.
- **Does several files in a row.** One bad file doesn't stop the rest.

## Setup

You need Python 3.10 or newer, [FFmpeg](https://ffmpeg.org/download.html) on
your PATH, and a Mistral API key from <https://console.mistral.ai>. The account
needs API credit; Mistral's free plan stopped including API use in November
2026. Voxtral Small Transcribe 3 cost $0.004 a minute at the end of 2026, or
about 24 cents an hour.

```
pip install -r requirements.txt
python main.py
```

It asks for the key the first time and remembers it. Setting `MISTRAL_API_KEY`
works too.

## Voices

After a transcription, type in who everyone is and click **Remember These
Voices**. Next time, pick that group from the **Voices** menu.

Each group is a folder of clips you can look through and change:

```
voices/
    My Podcast/
        Alice.wav
        Bob.wav
        vocabulary.txt
```

A clip should be 3 to 15 seconds of one person talking without interruption.
Up to eight people per group. `vocabulary.txt` is optional: names and terms that
keep getting misheard, one per line.

The clips stay on your computer except when they're sent to Mistral with a
recording, and git ignores the folder. A saved clip is never replaced; to redo
one, delete the file first.

## Double-checking voices

Tick **Double-check voices** and, once Mistral is done, a second model listens
to every line on your own computer. A line that sounds like another speaker is
marked `Name (?)`, and the export lists each one with who it sounds like. Labels
are never changed for you, since either machine could be the wrong one.

It's free, needs no graphics card, and adds a few minutes to a long recording.
It works with or without saved voices, and it's good at spotting played clips.
Lines under a second and a half are too short to judge. To check a transcript
that's already on screen, click **Double-Check This Transcript**. It keeps the
names you've typed.

The 26 MB model comes with NeoTranscribe, in [`models`](models/README.md). It's
[WeSpeaker](https://github.com/wenet-e2e/wespeaker) ResNet34-LM, trained on
VoxCeleb ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), as
published by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

## What it keeps

Finished pieces, and the names you type in, are saved so nothing has to be paid
for again. They stay until you delete them, in `%APPDATA%\NeoTranscribe\jobs` on
Windows or `~/.config/neotranscribe/jobs` on Linux. That's the full text of
whatever was said, so for anything private, use **Recording > Forget This
Recording** when you're done. **Recording > Transcribe Again From Scratch** is
for when Mistral sent back nonsense, and costs the same as the first time.

If a request times out it's sent again, and Mistral may charge for both.

## Command line

```
python cli.py episode.mp3                                    # timed lines, beside the recording
python cli.py episode.mp3 --voices "My Podcast" --readable   # Markdown for reading
python cli.py episode.mp3 --check-voices                     # mark doubtful speakers with (?)
python cli.py episode.mp3 --fresh                            # start over, and pay again
python cli.py episode.mp3 --forget                           # delete its saved pieces
python cli.py episode.mp3 --add-voice "My Podcast" Alice 1:23 1:33
```

`--readable` joins each person's sentences into whole turns, with a time marker
every 15 minutes. `python cli.py --help` lists the rest.

## Making an .exe

```
pip install pyinstaller
python build.py
```

FFmpeg still has to be installed on the computer that runs it.

## Tests

```
python -m unittest
```

They run against a stand-in for Mistral, so they're free and need no key, but
they do need FFmpeg.

## How it fits together

| File | What it does |
|---|---|
| `src/job.py` | Runs one recording from start to finish |
| `src/audio.py` | Finds the pauses and cuts the audio |
| `src/api_client.py` | Talks to Mistral, and retries when it's busy |
| `src/voices.py` | Saves and loads voice clips |
| `src/voicecheck.py` | Listens again for mislabelled lines |
| `src/transcript.py` | Writes the result out |
| `src/main_window.py`, `src/worker.py` | The window |
| `cli.py` | The command line |
