import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from src import api_client, audio, config, job, voices
from src.transcript import Transcript
from tests.fake_mistral import FakeMistral, make_recording

ROB, ALI, AUSTIN, NATALIE = 300, 500, 700, 900


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.server = FakeMistral()
        self.addCleanup(self.server.close)
        for target, value in (
            ("src.api_client.API_URL", self.server.url),
            ("src.api_client.RETRY_WAITS", (0, 0)),
            ("src.job.jobs_dir", lambda: self.dir / "jobs"),
            ("src.voices.voices_dir", lambda: self.dir / "voices"),
            ("cli.voices_dir", lambda: self.dir / "voices"),
            ("src.audio.CHUNK_SECONDS", 40),
            ("src.audio.SINGLE_REQUEST_SECONDS", 50),
            ("src.audio.CUT_SEARCH_SECONDS", 8),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.path = str(self.dir / "show.mp3")

    def record(self, *turns):
        return make_recording(self.path, turns)

    def who(self, transcript):
        """tone -> the set of labels it was given"""
        out = {}
        for s in transcript.segments:
            out.setdefault(int(s.text.split()[0][4:]), set()).add(s.speaker_id)
        return out


# Rob opens the first piece, Natalie the second, Austin the third
LONG = ((ROB, 8), (ALI, 9), (AUSTIN, 8), (NATALIE, 9),
        (NATALIE, 8), (AUSTIN, 9), (ROB, 8), (ALI, 9),
        (AUSTIN, 8), (NATALIE, 9), (ALI, 8), (ROB, 9))


class TestSpeakers(Case):
    def test_labels_hold_across_pieces(self):
        starts = self.record(*LONG)
        transcript = job.run(self.path, "k")
        self.assertGreaterEqual(len(self.server.requests), 3)
        labels = self.who(transcript)
        self.assertEqual(labels, {ROB: {"speaker_1"}, ALI: {"speaker_2"},
                                  AUSTIN: {"speaker_3"}, NATALIE: {"speaker_4"}})
        # Nothing lost at the cuts, and the clock never drifts
        self.assertEqual(len(transcript.segments), len(LONG))
        for segment, start in zip(transcript.segments, starts):
            self.assertAlmostEqual(segment.start, start, delta=0.4)

    def test_newcomer_in_a_later_piece_gets_a_new_label(self):
        self.record((ROB, 9), (ALI, 9), (ROB, 9), (ALI, 9),
                    (AUSTIN, 9), (ROB, 9), (AUSTIN, 9), (ALI, 9))
        labels = self.who(job.run(self.path, "k"))
        self.assertEqual(labels, {ROB: {"speaker_1"}, ALI: {"speaker_2"},
                                  AUSTIN: {"speaker_3"}})

    def test_saved_voices_are_named(self):
        self.record(*LONG)
        first = job.run(self.path, "k")
        saved, skipped = voices.remember(
            self.path, first.as_dicts(),
            {"speaker_1": "Rob", "speaker_2": "Ali", "speaker_3": "Austin"}, "Show")
        self.assertEqual((saved, skipped), (["Rob", "Ali", "Austin"], []))
        labels = self.who(job.run(self.path, "k", voices.load_group("Show")))
        self.assertEqual(labels, {ROB: {"Rob"}, ALI: {"Ali"}, AUSTIN: {"Austin"},
                                  NATALIE: {"speaker_1"}})

    def test_handpicked_clip_is_never_replaced(self):
        self.record(*LONG)
        segments = job.run(self.path, "k").as_dicts()
        voices.remember(self.path, segments, {"speaker_1": "Rob"}, "Show")
        clip = self.dir / "voices" / "Show" / "Rob.wav"
        before = clip.read_bytes()
        self.assertEqual(voices.remember(
            self.path, segments, {"speaker_2": "rob"}, "Show"), ([], ["rob"]))
        self.assertEqual(clip.read_bytes(), before)

    def test_vocabulary_is_sent(self):
        self.record((ROB, 5))
        folder = self.dir / "voices" / "Show"
        folder.mkdir(parents=True)
        (folder / "vocabulary.txt").write_text("Zacny\n\nGeneral Krell\n", encoding="utf-8")
        job.run(self.path, "k", voices.load_group("Show"))
        self.assertEqual([v for k, v in self.server.requests[0] if k == "context_bias"],
                         ["Zacny", "General Krell"])

    def test_clip_avoids_crosstalk(self):
        def seg(start, end, who):
            return {"start": start, "end": end, "speaker_id": who,
                    "text": "word " * int((end - start) * 3)}
        piece = voices.best_stretch(
            [seg(0, 12, "a"), seg(5, 7, "b"), seg(20, 26, "a")], "a")
        self.assertEqual((piece.start, piece.end), (20, 26))


    def test_someone_who_only_speaks_briefly_keeps_their_number(self):
        quiet = [(ROB, 7), (ALI, 1.6), (ROB, 7), (ALI, 1.6), (ROB, 7), (ALI, 1.6)]
        self.record(*quiet * 3)
        labels = self.who(job.run(self.path, "k"))
        self.assertGreaterEqual(len(self.server.requests), 2)
        self.assertEqual(labels, {ROB: {"speaker_1"}, ALI: {"speaker_2"}})

    def test_a_ninth_voice_is_refused(self):
        self.record((ROB, 6), (ALI, 6))
        folder = self.dir / "voices" / "Full"
        folder.mkdir(parents=True)
        for n in range(8):
            make_recording(folder / f"p{n}.wav", [(300 + n * 100, 5)])
        transcript = job.run(self.path, "k")
        saved, skipped = voices.remember(
            self.path, transcript.as_dicts(), {"speaker_1": "Ninth"}, "Full")
        self.assertEqual((saved, skipped), ([], ["Ninth"]))
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(
                cli.main([self.path, "--add-voice", "Full", "Ninth", "0", "5"]), 1)
        self.assertIn("holds 8", err.getvalue())
        voices.load_group("Full")


class TestNothingPaidTwice(Case):
    def test_no_voice_check_failure_loses_the_transcript(self):
        self.record((ROB, 5), (ALI, 5))
        with mock.patch("src.voicecheck.check", side_effect=RuntimeError("boom")):
            transcript = job.run(self.path, "k", check_voices=True)
        self.assertEqual(len(transcript.segments), 2)
        self.assertIn("boom", transcript.note)
        with mock.patch.dict("sys.modules", {"numpy": None}):
            transcript = job.run(self.path, "k", check_voices=True)
        self.assertIn("pip install -r requirements.txt", transcript.note)

    def test_silence_is_mentioned_and_can_be_retried(self):
        self.record((ROB, 5), (ALI, 5))
        nothing = {"text": "", "segments": []}
        with mock.patch("src.job.transcribe", return_value=nothing), \
                mock.patch("src.job.SUSPICIOUS_SECONDS", 5):
            self.assertIn("heard no words", job.run(self.path, "k").note)
        self.assertEqual(job.run(self.path, "k").segments, [])
        self.assertEqual(len(job.run(self.path, "k", fresh=True).segments), 2)

    def test_forgetting_leaves_other_recordings_alone(self):
        self.record((ROB, 5))
        other = str(self.dir / "show-2.mp3")
        make_recording(other, [(ALI, 5)])
        for path in (self.path, other):
            job.run(path, "k")
        self.assertTrue(job.is_finished(self.path))
        self.assertEqual(job.forget(self.path), 1)
        self.assertFalse(job.was_paid_for(self.path))
        self.assertTrue(job.is_finished(other))

    def test_failure_keeps_finished_pieces(self):
        self.record(*LONG)
        self.server.failures = {3: (402, {})}
        with self.assertRaises(api_client.TranscriptionError) as caught:
            job.run(self.path, "k")
        self.assertIn("credit", str(caught.exception))
        self.assertEqual(len(self.server.requests), 3)
        transcript = job.run(self.path, "k")
        self.assertEqual(len(self.server.requests), 4)       # only the missing one
        self.assertEqual(len(transcript.segments), len(LONG))
        self.assertTrue(all(len(v) == 1 for v in self.who(transcript).values()))
        job.run(self.path, "k")
        self.assertEqual(len(self.server.requests), 4)       # all saved now

    def test_busy_server_is_retried(self):
        self.record((ROB, 5))
        self.server.failures = {1: (429, {"Retry-After": "0"}), 2: (503, {})}
        notes = []
        job.run(self.path, "k", progress=notes.append)
        self.assertEqual(len(self.server.requests), 3)
        self.assertTrue(any("rate-limiting" in n for n in notes))

    def test_bad_key_is_not_retried(self):
        self.record((ROB, 5))
        self.server.failures = {1: (401, {})}
        with self.assertRaises(api_client.TranscriptionError):
            job.run(self.path, "k")
        self.assertEqual(len(self.server.requests), 1)

    def test_cancel(self):
        self.record(*LONG)
        with self.assertRaises(api_client.Cancelled):
            job.run(self.path, "k", cancelled=lambda: len(self.server.requests) >= 1)
        self.assertEqual(len(self.server.requests), 1)


class TestAudio(Case):
    def test_cuts_land_in_silence(self):
        starts = self.record(*LONG)
        for piece in audio.plan(self.path)[1:]:
            self.assertTrue(any(-0.55 < piece.start - s <= 0.05 for s in starts), piece)

    def test_not_audio(self):
        Path(self.path).write_text("hello")
        with self.assertRaises(audio.AudioError):
            job.run(self.path, "k")

    def test_missing_ffmpeg_says_so(self):
        with mock.patch("src.audio.shutil.which", return_value=None):
            with self.assertRaisesRegex(audio.AudioError, "isn't installed"):
                audio.duration("x.mp3")


class TestTranscript(unittest.TestCase):
    def setUp(self):
        self.t = Transcript.from_segments([
            {"text": "Hello.", "start": 1, "end": 2, "speaker_id": "speaker_1"},
            {"text": "Welcome back.", "start": 2, "end": 3, "speaker_id": "speaker_1"},
            {"text": "Hi.", "start": 4, "end": 5, "speaker_id": "Natalie"},
            {"text": "Later on.", "start": 1000, "end": 1001, "speaker_id": "Natalie"},
            {"text": None, "start": None, "end": None, "speaker_id": None},
            {"text": "Who?", "start": 1002, "end": 1003, "speaker_id": None},
        ])

    def test_missing_fields_are_survivable(self):
        self.assertIn("Unknown: Who?", self.t.format_transcript())

    def test_timed_lines(self):
        self.assertTrue(self.t.format_transcript().startswith(
            "[00:00:01] Speaker 1: Hello.\n[00:00:02] Speaker 1: Welcome back."))

    def test_readable(self):
        text = self.t.format_readable("Show")
        self.assertIn("### [0:00:00]\n\n**Speaker 1:** Hello. Welcome back.\n\n"
                      "**Natalie:** Hi.\n\n### [0:15:00]\n\n**Natalie:** Later on.", text)

    def test_speaker_ten_comes_after_nine(self):
        t = Transcript.from_segments(
            [{"text": "x", "start": n, "end": n, "speaker_id": f"speaker_{n}"}
             for n in (10, 9, 1)])
        self.assertEqual(t.get_speaker_ids(), ["speaker_1", "speaker_9", "speaker_10"])


class TestCommandLine(Case):
    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main([self.path, "-k", "k", *args])
        return code, out.getvalue()

    def test_writes_beside_the_recording_and_never_over(self):
        self.record((ROB, 5))
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.run_cli()[0], 0)
        self.assertTrue((self.dir / "show_transcript.txt").exists())
        self.assertTrue((self.dir / "show_transcript (2).txt").exists())
        self.assertEqual(len(self.server.requests), 1)

    def test_add_voice_then_use_it(self):
        self.record((ROB, 8), (ALI, 8))
        self.assertEqual(self.run_cli("--add-voice", "Show", "Ali", "0:09", "0:15")[0], 0)
        code, _ = self.run_cli("--voices", "Show", "--readable")
        self.assertEqual(code, 0)
        self.assertIn("**Ali:** tone500", (self.dir / "show_transcript.md").read_text())

    def test_unknown_group(self):
        self.record((ROB, 5))
        code, text = self.run_cli("--voices", "Nope")
        self.assertEqual(code, 1)
        self.assertIn("no voice group", text)


class TestConfig(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "Windows keeps it private already")
    def test_only_the_owner_can_read_the_key(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("src.config._config_dir", lambda name="": Path(tmp)):
            config.set_api_key("secret")
            self.assertEqual((Path(tmp) / "config.json").stat().st_mode & 0o777, 0o600)

    def test_key_saved_under_the_old_name_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "VoxtralTranscriber"
            old.mkdir()
            (old / "config.json").write_text('{"api_key": "old"}')
            with mock.patch("src.config._config_dir", lambda n="NeoTranscribe": Path(tmp) / n), \
                    mock.patch.dict(os.environ):
                os.environ.pop("MISTRAL_API_KEY", None)
                self.assertEqual(config.get_api_key(), "old")
                config.set_api_key("new")
                self.assertEqual(config.get_api_key(), "new")


if __name__ == "__main__":
    unittest.main()
