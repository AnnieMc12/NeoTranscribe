"""Drives the real window, offscreen, against the stand-in server."""

import os
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src import main_window  # noqa: E402
from tests.fake_mistral import make_recording  # noqa: E402
from tests.test_neotranscribe import ALI, LONG, ROB, Case  # noqa: E402


class TestWindow(Case):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.popups = []
        for target, value in (
            ("src.main_window.get_api_key", lambda: "a-long-enough-key"),
            ("src.main_window.output_dir", lambda: self.dir / "Output"),
            ("src.main_window.load_config", dict),
            ("src.main_window.save_config", lambda c: None),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for kind in ("critical", "information", "warning"):
            patcher = mock.patch.object(
                QMessageBox, kind, lambda *a: self.popups.append(a[-1]))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.window = main_window.MainWindow()

    def wait(self, until=None, seconds=40):
        until = until or (lambda: self.window._worker is None)
        end = time.time() + seconds
        while time.time() < end:
            self.app.processEvents()
            if until():
                return
            time.sleep(0.01)
        self.fail("timed out")

    def files(self, n):
        paths = []
        for i in range(n):
            paths.append(str(self.dir / f"file{i}.mp3"))
            make_recording(paths[-1], [(ROB, 5), (ALI, 5)])
        return paths

    def test_single_file_then_name_and_remember(self):
        self.record(*LONG)
        self.window._files_given([self.path])
        self.window._start()
        self.assertFalse(self.window._start_btn.isEnabled())
        self.wait()
        self.assertEqual(len(self.window._speaker_inputs), 4)
        self.assertTrue(self.window._export_btn.isEnabled())
        self.window._speaker_inputs["speaker_1"].setText("Rob")
        with mock.patch.object(main_window.QInputDialog, "getItem",
                               return_value=("My Show", True)):
            self.window._remember_voices()
        self.assertTrue((self.dir / "voices" / "My Show" / "Rob.wav").exists())
        self.assertEqual(self.window._voices_box.currentData(), "My Show")
        self.assertIn("Rob: tone300", self.window._view.toPlainText())

    def test_queue_carries_on_past_a_bad_file(self):
        paths = self.files(3)
        Path(paths[1]).write_text("not audio")
        self.window._files_given(paths)
        self.window._start()
        self.wait()
        saved = sorted(p.name for p in (self.dir / "Output").iterdir())
        self.assertEqual(saved, ["file0_transcript.txt", "file2_transcript.txt"])
        status = self.window.statusBar().currentMessage()
        self.assertIn("2 of 3 saved", status)
        self.assertIn("file1.mp3", status)

    def test_no_credit_stops_the_queue_once(self):
        self.server.failures = {n: (402, {}) for n in range(1, 9)}
        self.window._files_given(self.files(3))
        self.window._start()
        self.wait(lambda: self.window._worker is None and self.popups)
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(len(self.popups), 1)
        self.assertIn("credit", self.popups[0])

    def test_double_check_box_reaches_the_job(self):
        self.record((ROB, 5), (ALI, 5))
        seen = []

        def check(path, transcript, group, **kw):
            seen.append(path)
            transcript.segments[1].doubt = transcript.segments[0].speaker_id
            return 1

        self.window._check_box.setChecked(True)
        self.window._files_given([self.path])
        with mock.patch("src.voicecheck.check", check):
            self.window._start()
            self.wait()
        self.assertEqual(seen, [self.path])
        self.assertIn("Speaker 2 (?):", self.window._view.toPlainText())
        self.assertIn("marked 1 line with (?)", self.window.statusBar().currentMessage())

    def test_cancel_then_carry_on(self):
        self.record(*LONG)
        self.window._files_given([self.path])
        self.window._start()
        self.wait(lambda: len(self.server.requests) >= 1)
        self.window._cancel()
        self.wait()
        asked = len(self.server.requests)
        self.window._start()
        self.wait()
        self.assertIsNotNone(self.window._transcript)
        self.assertLess(asked, len(self.server.requests))


if __name__ == "__main__":
    unittest.main()
