"""The NeoTranscribe window."""

import os
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import audio, job, voices
from .api_client import MAX_REFERENCES, PRICE_PER_MINUTE
from .audio import SUPPORTED_EXTENSIONS, AudioError
from .config import get_api_key, load_config, output_dir, save_config, set_api_key, voices_dir
from .transcript import Transcript
from .worker import TranscriptionWorker

AUDIO_FILTER = (
    "Recordings (" + " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
    + ");;All files (*)"
)
FORMATS = "MP3, WAV, M4A, FLAC, OGG, Opus, or a video"

# Wrong key, or no credit: every other file in a queue would fail the same way
STOP_THE_QUEUE = {401, 402}


def _button_style(color: str, hover: str) -> str:
    return (
        f"QPushButton {{ background-color: {color}; color: white; padding: 6px 20px;"
        " border-radius: 4px; font-weight: bold; }"
        "QPushButton:disabled { background-color: #ccc; color: #888; }"
        f"QPushButton:hover:!disabled {{ background-color: {hover}; }}"
    )


def _size(path: str) -> str:
    size = float(os.path.getsize(path))
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def unused(path: Path) -> Path:
    """A path nothing is at yet: 'x.txt', then 'x (2).txt'."""
    candidate, n = path, 2
    while candidate.exists():
        candidate, n = path.with_name(f"{path.stem} ({n}){path.suffix}"), n + 1
    return candidate


class DropZone(QLabel):
    """Takes audio files dragged onto it."""

    def __init__(self, on_files, parent=None):
        super().__init__(parent)
        self._on_files = on_files
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(90)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._paint("#aaa", "#666", "#fafafa")

    def _paint(self, border: str, text: str, background: str):
        self.setStyleSheet(
            f"QLabel {{ border: 2px dashed {border}; border-radius: 8px; padding: 16px;"
            f" color: {text}; background-color: {background}; }}")

    @staticmethod
    def _audio_files(mime) -> list[str]:
        return [u.toLocalFile() for u in mime.urls()
                if Path(u.toLocalFile()).suffix.lower() in SUPPORTED_EXTENSIONS]

    def dragEnterEvent(self, event):
        if self._audio_files(event.mimeData()):
            event.acceptProposedAction()
            self._paint("#4a90d9", "#4a90d9", "#e8f0fe")

    def dragLeaveEvent(self, event):
        self._paint("#aaa", "#666", "#fafafa")

    def dropEvent(self, event):
        self._paint("#aaa", "#666", "#fafafa")
        files = self._audio_files(event.mimeData())
        if files:
            self._on_files(files)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeoTranscribe")
        self.resize(820, 700)

        self._selected_file: str | None = None
        self._transcribed_file: str | None = None
        self._transcript: Transcript | None = None
        self._finished: dict[str, Transcript] = {}    # the batch's, by path
        self._speaker_inputs: dict[str, QLineEdit] = {}
        self._worker: TranscriptionWorker | None = None
        self._closing = False

        self._queue: list[str] = []
        self._queue_at = -1          # which file is running; -1 when none is
        self._queue_failed: list[str] = []
        self._queue_saved = 0
        self._next = None            # what to do once the thread has ended

        self._build_menu()
        self._build_ui()
        self._refresh_voices()
        self._set_status("Ready")
        self._update_controls()
        if not get_api_key():
            QTimer.singleShot(300, self._prompt_api_key)

    # ── Building the window ───────────────────────────────────────────

    def _build_menu(self):
        settings = self.menuBar().addMenu("&Settings")
        for label, action in (
            ("Set API &Key...", self._prompt_api_key),
            ("Open &Voices Folder", lambda: self._open_folder(voices_dir())),
            ("Open &Output Folder", lambda: self._open_folder(output_dir())),
        ):
            item = QAction(label, self)
            item.triggered.connect(lambda _=False, run=action: run())
            settings.addAction(item)
        recording = self.menuBar().addMenu("&Recording")
        self._recording_actions = []
        for label, action in (
            ("Transcribe Again From &Scratch...", self._start_fresh),
            ("&Forget This Recording...", self._forget),
        ):
            item = QAction(label, self)
            item.triggered.connect(lambda _=False, run=action: run())
            recording.addAction(item)
            self._recording_actions.append(item)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(10)
        layout.setContentsMargins(12, 12, 12, 12)

        # Options
        options = QHBoxLayout()
        options.addWidget(QLabel("Voices:"))
        self._voices_box = QComboBox()
        self._voices_box.setMinimumWidth(220)
        self._voices_box.setToolTip(
            "Label speakers by name, using clips saved from an earlier recording.")
        self._voices_box.activated.connect(self._voices_chosen)
        options.addWidget(self._voices_box)
        self._check_box = QCheckBox("Double-check voices")
        self._check_box.setToolTip(
            "Listen again with a small model on this computer, and mark with (?) any line\n"
            "that sounds like someone else. Free, adds a few minutes, and doesn't use\n"
            "the graphics card.")
        self._check_box.setChecked(bool(load_config().get("check_voices")))
        self._check_box.toggled.connect(self._check_toggled)
        options.addWidget(self._check_box)
        options.addStretch()
        self._queue_mode = QCheckBox("Do several files")
        self._queue_mode.setToolTip(
            "Transcribe a list of files one after another, saving each to the Output folder.")
        self._queue_mode.toggled.connect(self._mode_changed)
        options.addWidget(self._queue_mode)
        layout.addLayout(options)

        # File
        self._drop_zone = DropZone(self._files_given)
        layout.addWidget(self._drop_zone)
        row = QHBoxLayout()
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._browse)
        row.addWidget(self._browse_btn)
        self._file_label = QLabel("")
        row.addWidget(self._file_label, 1)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._cancel)
        row.addWidget(self._cancel_btn)
        self._start_btn = QPushButton("Transcribe")
        self._start_btn.setStyleSheet(_button_style("#4a90d9", "#357abd"))
        self._start_btn.clicked.connect(self._start)
        row.addWidget(self._start_btn)
        layout.addLayout(row)

        # Queue
        self._queue_group = QGroupBox("Files to do")
        queue_layout = QVBoxLayout(self._queue_group)
        self._queue_list = QListWidget()
        self._queue_list.setMaximumHeight(130)
        self._queue_list.setToolTip("Double-click a finished file to open its transcript.")
        self._queue_list.itemDoubleClicked.connect(
            lambda item: self._open_finished(self._queue_list.row(item)))
        queue_layout.addWidget(self._queue_list)
        queue_row = QHBoxLayout()
        self._queue_progress = QProgressBar()
        queue_row.addWidget(self._queue_progress, 1)
        self._clear_btn = QPushButton("Clear")
        self._clear_btn.clicked.connect(self._clear_queue)
        queue_row.addWidget(self._clear_btn)
        queue_layout.addLayout(queue_row)
        self._queue_group.setVisible(False)
        layout.addWidget(self._queue_group)

        # Transcript
        self._view = QTextEdit()
        self._view.setReadOnly(True)
        self._view.setPlaceholderText("The transcript will appear here.")
        self._view.setStyleSheet(
            "QTextEdit { font-family: Consolas, 'Courier New', monospace; font-size: 10pt; }")
        layout.addWidget(self._view, 1)

        # Speakers
        self._speaker_group = QGroupBox("Who's who")
        speaker_layout = QVBoxLayout(self._speaker_group)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(150)
        inner = QWidget()
        self._speaker_grid = QGridLayout(inner)
        scroll.setWidget(inner)
        speaker_layout.addWidget(scroll)
        speaker_row = QHBoxLayout()
        speaker_row.addStretch()
        self._remember_btn = QPushButton("Remember These Voices...")
        self._remember_btn.setToolTip(
            "Save a short clip of each person, so the next recording labels them by name.")
        self._remember_btn.clicked.connect(self._remember_voices)
        speaker_row.addWidget(self._remember_btn)
        apply_btn = QPushButton("Apply Names")
        apply_btn.clicked.connect(self._apply_names)
        speaker_row.addWidget(apply_btn)
        speaker_layout.addLayout(speaker_row)
        self._speaker_group.setVisible(False)
        layout.addWidget(self._speaker_group)

        # Export
        export_row = QHBoxLayout()
        export_row.addStretch()
        self._recheck_btn = QPushButton("Double-Check This Transcript")
        self._recheck_btn.setToolTip(
            "Listen again on this computer and mark the lines that sound like someone\n"
            "else. Free, and it keeps the names you've typed.")
        self._recheck_btn.clicked.connect(self._double_check)
        export_row.addWidget(self._recheck_btn)
        self._export_btn = QPushButton("Export Transcript...")
        self._export_btn.clicked.connect(self._export)
        export_row.addWidget(self._export_btn)
        layout.addLayout(export_row)
        self._mode_changed(False)

    def _update_controls(self):
        """Set every control from the state the window is in."""
        busy = self._worker is not None
        several = self._queue_mode.isChecked()
        ready = bool(self._queue) if several else self._selected_file is not None
        self._start_btn.setEnabled(ready and not busy)
        self._start_btn.setText(
            f"Transcribe {len(self._queue)} Files" if several and len(self._queue) > 1
            else "Transcribe")
        self._cancel_btn.setVisible(busy)
        for widget in (self._browse_btn, self._drop_zone, self._queue_mode,
                       self._voices_box, self._check_box, self._clear_btn):
            widget.setEnabled(not busy)
        self._queue_group.setVisible(several)
        self._file_label.setVisible(not several)
        has_result = self._transcript is not None and not busy and not several
        self._export_btn.setEnabled(has_result)
        self._recheck_btn.setEnabled(has_result)
        for action in self._recording_actions:
            action.setEnabled(not busy and not several and self._selected_file is not None)
        self._speaker_group.setVisible(has_result and bool(self._speaker_inputs))

    def _set_status(self, text: str):
        self.statusBar().showMessage(text)

    @staticmethod
    def _open_folder(folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ── API key ───────────────────────────────────────────────────────

    def _prompt_api_key(self) -> bool:
        current = get_api_key()
        hint = f"\n\nThe saved key ends in ...{current[-4:]}" if len(current) > 8 else ""
        key, ok = QInputDialog.getText(
            self, "Mistral API key", "Paste your Mistral API key:" + hint,
            QLineEdit.EchoMode.Password)
        if ok and key.strip():
            set_api_key(key.strip())
            self._set_status("API key saved.")
        return bool(get_api_key())

    # ── Voices ────────────────────────────────────────────────────────

    def _refresh_voices(self, choose: str | None = None):
        wanted = choose if choose is not None else load_config().get("voices", "")
        self._voices_box.clear()
        self._voices_box.addItem("None: label them Speaker 1, 2, 3", "")
        for name in voices.list_groups():
            self._voices_box.addItem(name, name)
        self._voices_box.setCurrentIndex(max(0, self._voices_box.findData(wanted)))

    def _voices_chosen(self, _index: int):
        config = load_config()
        config["voices"] = self._voices_box.currentData() or ""
        save_config(config)

    def _check_toggled(self, on: bool):
        config = load_config()
        config["check_voices"] = on
        save_config(config)

    def _remember_voices(self):
        self._apply_names()
        generic = {f"Speaker {n}" for n in range(1, 100)} | {"Unknown"}
        names = {
            sid: self._transcript.get_display_name(sid)
            for sid in self._transcript.get_speaker_ids()
            if self._transcript.get_display_name(sid) not in generic
        }
        if not names:
            QMessageBox.information(
                self, "Name them first",
                "Type in who each speaker is, then this can save what they sound like.")
            return
        group, ok = QInputDialog.getItem(
            self, "Remember these voices", "Save them for which show or group?",
            voices.list_groups(), 0, True)
        if not ok or not group.strip():
            return
        try:
            saved, skipped = voices.remember(
                self._transcribed_file, self._transcript.as_dicts(), names, group)
        except (AudioError, OSError, ValueError) as e:
            QMessageBox.warning(self, "Couldn't save the voices", str(e))
            return
        group = voices.safe_name(group)
        self._refresh_voices(group)
        self._voices_chosen(0)
        text = f"Saved to '{group}': {', '.join(saved) or 'nobody new'}."
        if skipped:
            text += ("\n\nLeft out, because they're already saved, never talk long enough "
                     f"for a clean clip, or there's no room (a group holds {MAX_REFERENCES}): "
                     f"{', '.join(skipped)}.")
        QMessageBox.information(self, "Voices", text)

    # ── Choosing files ────────────────────────────────────────────────

    def _mode_changed(self, several: bool):
        self._drop_zone.setText(
            f"Drop {'recordings' if several else 'a recording'} here\n\n{FORMATS}")
        # What's on screen has to be what the names and Export belong to
        self._show_transcript(None if several else self._transcript)
        self._update_controls()

    def _show_transcript(self, transcript: Transcript | None):
        self._view.setPlainText(transcript.format_transcript() if transcript else "")

    def _browse(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose audio", "", AUDIO_FILTER)
        if paths:
            self._files_given(paths)

    def _files_given(self, paths: list[str]):
        if self._worker is not None:
            return
        if len(paths) > 1 and not self._queue_mode.isChecked():
            self._queue_mode.setChecked(True)
        if self._queue_mode.isChecked():
            if self._queue_failed or self._queue_progress.value():
                self._clear_queue()     # the last batch is finished with
            for path in paths:
                if path not in self._queue:
                    self._queue.append(path)
                    self._queue_list.addItem(Path(path).name)
            self._set_status(f"{len(self._queue)} file(s) to do")
        else:
            self._selected_file = paths[0]
            self._file_label.setText(f"{Path(paths[0]).name}  ({_size(paths[0])})")
        self._update_controls()

    def _clear_queue(self):
        self._queue.clear()
        self._queue_failed.clear()
        self._finished.clear()
        self._queue_list.clear()
        self._queue_progress.setValue(0)
        self._update_controls()

    # ── Transcribing ──────────────────────────────────────────────────

    def _start(self):
        if self._worker is not None or not (get_api_key() or self._prompt_api_key()):
            return
        paths = self._queue if self._queue_mode.isChecked() else [self._selected_file]
        if not self._ok_to_pay_again(paths):
            return
        if self._queue_mode.isChecked():
            self._queue_failed.clear()
            self._queue_saved = 0
            self._finished.clear()
            self._queue_progress.setMaximum(len(self._queue))
            self._queue_progress.setValue(0)
            for i, path in enumerate(self._queue):
                self._queue_list.item(i).setText(Path(path).name)
            self._queue_at = 0
            self._run(self._queue[0])
        else:
            self._transcript = None
            self._view.clear()
            self._run(self._selected_file)

    def _ok_to_pay_again(self, paths: list[str], fresh: bool = False) -> bool:
        """Ask first if some of this has been paid for already.

        Different voices make it a different job, which is easy to walk into:
        saving the voices from a recording switches to them.
        """
        again = list(paths)
        if not fresh:
            try:
                name = self._voices_box.currentData()
                group = voices.load_group(name) if name else None
                again = [p for p in paths
                         if job.was_paid_for(p) and not job.is_finished(p, group)]
            except (AudioError, OSError, ValueError):
                return True      # the job will say what's wrong better than this can
        if not again:
            return True
        try:
            minutes = sum(audio.duration(p) for p in again) / 60
            cost = f"about ${max(0.01, minutes * PRICE_PER_MINUTE):.2f}"
        except (AudioError, OSError):
            cost = "the same as the first time"
        names = ", ".join(Path(p).name for p in again)
        if fresh:
            text = f"Transcribe {names} again from the start? That costs {cost}."
        else:
            text = (f"{names} was transcribed before, but not with these voices, so this is "
                    f"a new job and costs {cost}.\n\nTo check who's talking in a transcript "
                    "you already have, Double-Check This Transcript is free.\n\nGo ahead?")
        return QMessageBox.question(
            self, "This costs money", text) == QMessageBox.StandardButton.Yes

    def _start_fresh(self):
        if (self._worker is None and self._selected_file
                and (get_api_key() or self._prompt_api_key())
                and self._ok_to_pay_again([self._selected_file], fresh=True)):
            self._transcript = None
            self._view.clear()
            self._run(self._selected_file, fresh=True)

    def _forget(self):
        if self._worker is not None or not self._selected_file:
            return
        name = Path(self._selected_file).name
        if QMessageBox.question(
                self, "Forget this recording",
                f"Delete what NeoTranscribe has saved about {name}? Transcripts you've "
                "exported stay where they are. Transcribing it again will cost the "
                "same as the first time.") != QMessageBox.StandardButton.Yes:
            return
        try:
            count = job.forget(self._selected_file)
        except OSError as e:
            QMessageBox.warning(self, "Couldn't delete it all", str(e))
            return
        if self._transcribed_file == self._selected_file:
            self._transcript = self._transcribed_file = None
            self._speaker_inputs.clear()
            self._view.clear()
        self._set_status(f"Forgot {name}." if count else f"Nothing was saved about {name}.")
        self._update_controls()

    def _double_check(self):
        if self._worker is None and self._transcript is not None:
            self._keep_names()
            self._run(self._transcribed_file, transcript=self._transcript)

    def _open_finished(self, row: int):
        """Bring one of a batch's transcripts back, to name people or export it."""
        transcript = self._finished.get(self._queue[row])
        if self._worker is not None or transcript is None:
            return
        self._transcript = transcript
        self._transcribed_file = self._selected_file = self._queue[row]
        self._file_label.setText(
            f"{Path(self._selected_file).name}  ({_size(self._selected_file)})")
        self._show_speakers()
        self._queue_mode.setChecked(False)
        self._set_status(transcript.note)

    def _run(self, path: str, fresh: bool = False, transcript: Transcript | None = None):
        worker = TranscriptionWorker(
            path, get_api_key(), self._voices_box.currentData() or "",
            self._check_box.isChecked(), self, fresh=fresh, transcript=transcript)
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.error.connect(self._on_error)
        worker.stopped.connect(self._on_stopped)
        # Only once the thread has really ended is it safe to let go of
        worker.finished.connect(self._on_thread_ended)
        self._worker = worker
        self._next = None
        self._update_controls()
        worker.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._set_status("Stopping once the current request is done...")

    def _on_progress(self, message: str):
        if self._queue_at >= 0:
            message = f"[{self._queue_at + 1}/{len(self._queue)}] {message}"
        self._set_status(message)

    def _on_done(self, transcript: Transcript):
        path = self._worker.file_path
        self._view.setPlainText(transcript.format_transcript())
        if self._queue_at < 0:
            self._transcript, self._transcribed_file = transcript, path
            self._show_speakers()
            self._set_status(f"Done. {transcript.note}".strip())
            return
        try:
            folder = output_dir()
            folder.mkdir(parents=True, exist_ok=True)
            target = unused(folder / f"{Path(path).stem}_transcript.txt")
            target.write_text(self._as_text(transcript, path), encoding="utf-8")
        except OSError as e:
            self._mark_queue(f"couldn't be saved: {e}", failed=True)
        else:
            marked = len(transcript.doubts())
            self._mark_queue(f"done, {marked} to check" if marked else "done")
            self._queue_saved += 1
            self._finished[path] = transcript
        self._advance_queue()

    def _on_error(self, message: str, status: int):
        if self._queue_at < 0:
            self._set_status("That didn't work.")
            self._next = lambda: QMessageBox.critical(self, "Couldn't transcribe", message)
            return
        self._mark_queue(message, failed=True)
        if status in STOP_THE_QUEUE:
            self._end_queue()
            self._next = lambda: QMessageBox.critical(self, "Stopped the queue", message)
        else:
            self._advance_queue()

    def _on_stopped(self):
        if self._queue_at >= 0:
            self._mark_queue("cancelled", failed=True)
            self._end_queue()
        self._set_status("Stopped. Start it again to carry on where it left off.")

    def _on_thread_ended(self):
        self._worker.deleteLater()
        self._worker = None
        self._cancel_btn.setEnabled(True)
        after, self._next = self._next, None
        self._update_controls()
        if self._closing:
            self.close()
        elif after:
            after()

    # ── Queue ─────────────────────────────────────────────────────────

    def _mark_queue(self, note: str, failed: bool = False):
        name = Path(self._queue[self._queue_at]).name
        self._queue_list.item(self._queue_at).setText(f"{name}  ({note})")
        if failed:
            self._queue_failed.append(name)

    def _advance_queue(self):
        self._queue_at += 1
        self._queue_progress.setValue(self._queue_at)
        if self._queue_at < len(self._queue):
            self._next = lambda: self._run(self._queue[self._queue_at])
        else:
            self._end_queue()

    def _end_queue(self):
        self._queue_at = -1
        text = f"{self._queue_saved} of {len(self._queue)} saved to {output_dir()}"
        if self._queue_failed:
            text += f". Didn't work: {', '.join(self._queue_failed)}"
        self._set_status(text)

    # ── Speakers and export ───────────────────────────────────────────

    def _show_speakers(self):
        while self._speaker_grid.count():
            widget = self._speaker_grid.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        self._speaker_inputs.clear()
        for row, sid in enumerate(self._transcript.get_speaker_ids()):
            name = self._transcript.get_display_name(sid)
            box = QLineEdit(name)
            box.returnPressed.connect(self._apply_names)
            box.editingFinished.connect(self._keep_names)
            self._speaker_grid.addWidget(QLabel(f"{name}:"), row, 0)
            self._speaker_grid.addWidget(box, row, 1)
            self._speaker_inputs[sid] = box

    def _keep_names(self):
        """Save the names as they're typed, so closing the window is safe."""
        if self._transcript is None:
            return
        for sid, box in self._speaker_inputs.items():
            if box.text().strip():
                self._transcript.set_display_name(sid, box.text().strip())
        try:
            job.save_names(self._transcript)
        except OSError:
            pass        # they're still in the window

    def _apply_names(self):
        self._keep_names()
        self._view.setPlainText(self._transcript.format_transcript())
        self._set_status("Names updated.")

    @staticmethod
    def _as_text(transcript: Transcript, path: str) -> str:
        return transcript.format_export(
            Path(path).name, datetime.now().strftime("%Y-%m-%d %H:%M"))

    def _export(self):
        stem = Path(self._transcribed_file).stem
        path, _ = QFileDialog.getSaveFileName(
            self, "Export transcript", f"{stem}_transcript.txt",
            "Timed lines (*.txt);;For reading (*.md)")
        if not path:
            return
        text = (self._transcript.format_readable(stem) if path.lower().endswith(".md")
                else self._as_text(self._transcript, self._transcribed_file))
        try:
            Path(path).write_text(text, encoding="utf-8")
        except OSError as e:
            QMessageBox.critical(self, "Couldn't save it", str(e))
        else:
            self._set_status(f"Saved {Path(path).name}")

    # ── Closing ───────────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._worker is None:
            self._keep_names()
            event.accept()
            return
        if self._closing:
            # Asked twice: don't make them wait for Mistral to answer
            self._worker.terminate()
            self._worker.wait(2000)
            event.accept()
            return
        # Finished pieces are already saved; let the thread wind down
        self._closing = True
        self._cancel()
        self._set_status("Closing once the current request is done. Close again to quit now.")
        event.ignore()
