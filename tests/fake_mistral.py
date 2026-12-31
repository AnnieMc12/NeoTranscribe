"""A stand-in for Mistral, for recordings whose speakers are musical tones.

It behaves the way the real service does where that matters here: strangers
are called speaker_1, speaker_2 in the order they talk, starting over with
every request, and anyone matching a reference clip gets the clip's name.
"""

import array
import base64
import json
import os
import subprocess
import tempfile
import threading
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, HTTPServer

RATE = 16000


def make_recording(path, turns, gap=0.5):
    """turns: list of (tone in Hz, seconds). Returns where each turn starts."""
    filters, starts, at = [], [], 0.0
    for i, (tone, seconds) in enumerate(turns):
        filters.append(f"sine=f={tone}:r={RATE}:d={seconds},apad=pad_dur={gap}[t{i}]")
        starts.append(at)
        at += seconds + gap
    joined = "".join(f"[t{i}]" for i in range(len(turns)))
    graph = ";".join(filters) + f";{joined}concat=n={len(turns)}:v=0:a=1[out]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-filter_complex", graph,
                    "-map", "[out]", "-ac", "1", str(path)], check=True)
    return starts


def hear(data):
    """Turn audio bytes into [(tone, start, end)]."""
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(data)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-f", "s16le",
                          "-ac", "1", "-ar", str(RATE), "-"],
                         capture_output=True, check=True).stdout
    os.unlink(f.name)
    samples = array.array("h", raw[:len(raw) // 2 * 2])
    step, turns = RATE // 10, []
    for i in range(0, len(samples) - step, step):
        frame = samples[i:i + step]
        if max(frame) < 500:
            continue
        crossings = sum(1 for a, b in zip(frame, frame[1:]) if (a < 0) != (b < 0))
        tone, t = round(crossings * 5 / 100) * 100, i / RATE
        if turns and turns[-1][0] == tone and t - turns[-1][2] < 0.25:
            turns[-1][2] = t + 0.1
        else:
            turns.append([tone, t, t + 0.1])
    return [t for t in turns if t[2] - t[1] > 0.35]


class FakeMistral:
    def __init__(self):
        self.requests = []       # what each request asked for
        self.failures = {}       # request number -> (status, headers)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                message = BytesParser(policy=HTTP).parsebytes(
                    b"Content-Type: " + self.headers["Content-Type"].encode()
                    + b"\r\n\r\n" + body)
                fields, audio = [], b""
                for part in message.iter_parts():
                    if part.get_filename():
                        audio = part.get_payload(decode=True)
                    else:
                        fields.append((part.get_param("name", header="content-disposition"),
                                       part.get_payload(decode=True).decode("utf-8")))
                outer.requests.append(fields)
                status, headers = outer.failures.get(len(outer.requests), (200, {}))
                reply = outer.answer(fields, audio) if status == 200 else {"message": "no"}
                data = json.dumps(reply).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def answer(fields, audio):
        known = {}
        clips = json.loads(dict(fields).get("speaker_references", "{}"))
        for name, clip in clips.items():
            tones = hear(base64.b64decode(clip))
            known[tones[0][0]] = name
        strangers, segments = {}, []
        for tone, start, end in hear(audio):
            who = known.get(tone) or strangers.setdefault(
                tone, f"speaker_{len(strangers) + 1}")
            words = " ".join([f"tone{tone}"] * max(1, int((end - start) * 2)))
            segments.append({"type": "transcription_segment", "text": f" {words}",
                             "start": start, "end": end, "speaker_id": who})
        return {"model": "fake", "text": " ".join(s["text"] for s in segments),
                "segments": segments}
