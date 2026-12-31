"""The voice check, with a stand-in model that tells tones apart."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src import job, voicecheck, voices
from src.transcript import STRANGER, Transcript
from tests.test_neotranscribe import ALI, AUSTIN, LONG, NATALIE, ROB, Case

TONES = (ROB, ALI, AUSTIN, NATALIE, 1100)


def tone_model(samples):
    """A voiceprint that points a different way for each tone."""
    crossings = np.count_nonzero(np.diff(np.signbit(samples)))
    tone = crossings / 2 / (len(samples) / voicecheck.RATE)
    vector = np.full(len(TONES), 0.05, np.float32)
    vector[min(range(len(TONES)), key=lambda i: abs(TONES[i] - tone))] = 1.0
    return vector


class TestVoiceCheck(Case):
    def setUp(self):
        super().setUp()
        patcher = mock.patch("src.voicecheck.load_model", lambda progress=None: tone_model)
        patcher.start()
        self.addCleanup(patcher.stop)

    def transcript(self, *turns, wrong=None):
        starts = self.record(*[(tone, length) for tone, length in turns])
        names = {ROB: "speaker_1", ALI: "speaker_2", AUSTIN: "speaker_3"}
        lines = [{"text": f"line {i}", "start": start + 0.1, "end": start + length - 0.1,
                  "speaker_id": (wrong or {}).get(i, names.get(tone, "speaker_1"))}
                 for i, ((tone, length), start) in enumerate(zip(turns, starts))]
        return Transcript.from_segments(lines)

    def doubts(self, transcript, group=None):
        count = voicecheck.check(self.path, transcript, group)
        found = {i: s.doubt for i, s in enumerate(transcript.segments) if s.doubt}
        self.assertEqual(count, len(found))
        return found

    def test_right_labels_are_left_alone(self):
        self.assertEqual(self.doubts(self.transcript(*[(ROB, 4), (ALI, 4)] * 4)), {})

    def test_wrong_label_is_marked_but_not_changed(self):
        t = self.transcript(*[(ROB, 4), (ALI, 4)] * 4, wrong={5: "speaker_1"})
        self.assertEqual(self.doubts(t), {5: "speaker_2"})
        self.assertEqual(t.segments[5].speaker_id, "speaker_1")

    def test_a_played_clip_sounds_like_nobody(self):
        t = self.transcript(*[(ROB, 4), (ALI, 4)] * 3, (1100, 4), wrong={6: "speaker_1"})
        self.assertEqual(self.doubts(t), {6: STRANGER})

    def test_short_lines_are_not_judged(self):
        t = self.transcript(*[(ROB, 4), (ALI, 4)] * 3, (ALI, 1.2), wrong={6: "speaker_1"})
        self.assertEqual(self.doubts(t), {})

    def test_saved_clip_catches_two_people_swapped_throughout(self):
        t = self.transcript(*[(ROB, 5), (ALI, 5)] * 3)
        clips = {who: voices.cut_clip(self.path, voicecheck.audio.Piece(a, a + 4))
                 for who, a in (("speaker_2", 0.2), ("speaker_1", 5.7))}
        found = self.doubts(t, voices.VoiceGroup("Show", clips))
        self.assertEqual(len(found), 6)

    def test_one_voice_has_nothing_to_compare(self):
        self.assertEqual(self.doubts(self.transcript((ROB, 4), (ROB, 4))), {})

    def test_whole_job_then_switching_it_on_costs_nothing(self):
        self.record(*LONG)
        job.run(self.path, "k")
        asked = len(self.server.requests)
        transcript = job.run(self.path, "k", check_voices=True)
        self.assertEqual(len(self.server.requests), asked)
        self.assertIn("nothing to question", transcript.note)

    def test_transcript_survives_a_failed_check(self):
        self.record((ROB, 5), (ALI, 5))
        with mock.patch("src.voicecheck.load_model",
                        side_effect=voicecheck.CheckError("No model.")):
            transcript = job.run(self.path, "k", check_voices=True)
        self.assertEqual(len(transcript.segments), 2)
        self.assertIn("didn't run. No model.", transcript.note)


class TestMarks(unittest.TestCase):
    def test_marks_show_up_in_every_format(self):
        t = Transcript.from_segments([
            {"text": "One.", "start": 1, "end": 4, "speaker_id": "Rob"},
            {"text": "Two.", "start": 5, "end": 8, "speaker_id": "Rob"},
            {"text": "Three.", "start": 9, "end": 12, "speaker_id": "Ali"}])
        t.segments[1].doubt, t.segments[2].doubt = "Ali", STRANGER
        t.set_display_name("Ali", "Alicia")
        self.assertIn("[00:00:05] Rob (?): Two.", t.format_transcript())
        export = t.format_export("a.mp3", "today")
        self.assertIn("[00:00:05] Rob: sounds like Alicia\n", export)
        self.assertIn("Alicia: sounds like nobody here", export)
        self.assertIn("**Rob:** One.\n\n**Rob (?):** Two.", t.format_readable("a"))

    def test_doubtful_lines_never_become_voice_clips(self):
        lines = [{"text": "word " * 40, "start": 0, "end": 12, "speaker_id": "a",
                  "doubt": "b"},
                 {"text": "word " * 20, "start": 20, "end": 26, "speaker_id": "a"}]
        self.assertEqual(voices.best_stretch(lines, "a").start, 20)


class TestModelFile(unittest.TestCase):
    def test_the_copy_in_the_repo_is_used_and_intact(self):
        with mock.patch("src.voicecheck.requests.get") as get:
            path = voicecheck._model_path(lambda m: None)
        get.assert_not_called()
        self.assertEqual(path, voicecheck.BUNDLED_MODEL)
        self.assertEqual(voicecheck.hashlib.sha256(path.read_bytes()).hexdigest(),
                         voicecheck.MODEL_SHA256)

    def fetch(self, content):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [content]
        with mock.patch("src.voicecheck.requests.get", return_value=response) as get, \
                mock.patch("src.voicecheck.BUNDLED_MODEL", Path("missing.onnx")):
            path = voicecheck._model_path(lambda m: None)
        return path, get

    def test_without_it_only_the_right_download_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("src.voicecheck.models_dir", lambda: Path(tmp)):
            with self.assertRaisesRegex(voicecheck.CheckError, "download properly"):
                self.fetch(b"something else")
            self.assertEqual(list(Path(tmp).iterdir()), [])
            digest = voicecheck.hashlib.sha256(b"model").hexdigest()
            with mock.patch("src.voicecheck.MODEL_SHA256", digest):
                path, _ = self.fetch(b"model")
                self.assertEqual(path.read_bytes(), b"model")
                _, get = self.fetch(b"again")
                get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
