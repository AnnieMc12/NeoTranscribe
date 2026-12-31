"""Runs a transcription without freezing the window."""

from PyQt6.QtCore import QThread, pyqtSignal

from . import job, voices
from .api_client import Cancelled, TranscriptionError
from .audio import AudioError


class TranscriptionWorker(QThread):
    # Not called "finished": QThread has a signal by that name which fires
    # when the thread has really stopped, and hiding it let the window throw
    # the thread away while it was still running.
    progress = pyqtSignal(str)
    done = pyqtSignal(object)     # Transcript
    error = pyqtSignal(str, int)  # message, HTTP status (0 if none)
    stopped = pyqtSignal()

    def __init__(self, file_path: str, api_key: str, group_name: str = "",
                 check_voices: bool = False, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.api_key = api_key
        self.group_name = group_name
        self.check_voices = check_voices
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            group = voices.load_group(self.group_name) if self.group_name else None
            transcript = job.run(
                self.file_path, self.api_key, group, check_voices=self.check_voices,
                progress=self.progress.emit, cancelled=lambda: self._cancelled)
        except Cancelled:
            self.stopped.emit()
        except TranscriptionError as e:
            self.error.emit(str(e), e.status_code or 0)
        except (AudioError, OSError, ValueError) as e:
            self.error.emit(str(e), 0)
        except Exception as e:
            self.error.emit(f"Something unexpected went wrong: {type(e).__name__}: {e}", 0)
        else:
            self.done.emit(transcript)
