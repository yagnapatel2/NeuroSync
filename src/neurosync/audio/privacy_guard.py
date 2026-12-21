"""NeuroSync macOS microphone privacy guard."""

import os
import select
import subprocess

from threading import Thread, Event
from time import monotonic
from queue import Empty

from neurosync.audio.speech_tracker import SpeechTracker


class PrivacyGuard:

    def __init__(self):

        self.status = "CHECKING MICROPHONE"
        self.tracker = None
        self.process = None
        self.worker = None

        self.stop_event = Event()
        self.resume_request = Event()
        self.pause_request = Event()

    @property
    def transcript(self):

        tracker = self.tracker

        if tracker is None or self.status != "LISTENING":
            return ""

        return tracker.transcript

    def set_status(self, status):

        if self.status != status:
            self.status = status
            print("Privacy:", status, flush=True)

    def pause(self, status):

        self.set_status(status)

        tracker = self.tracker
        self.tracker = None

        if tracker is not None:

            tracker.stop_event.set()
            tracker.close()

            while True:

                try:
                    tracker.queue.get_nowait()
                except Empty:
                    break

            tracker.transcript = ""

    def monitor(self):

        pending = b""
        external = "UNKNOWN"
        locked = False
        last_seen = monotonic()

        try:
            fd = self.process.stdout.fileno()

            while not self.stop_event.is_set():

                ready, _, _ = select.select(
                    [fd], [], [], 0.25
                )

                if ready:

                    data = os.read(fd, 4096)

                    if not data:
                        break

                    pending += data

                    while b"\n" in pending:

                        line, pending = pending.split(
                            b"\n", 1
                        )

                        external = line.decode().strip()
                        last_seen = monotonic()

                        if external != "CLEAR":

                            locked = True

                            self.pause(
                                "PRIVACY PAUSED - external input"
                            )

                elif monotonic() - last_seen > 1.0:

                    external = "UNKNOWN"
                    locked = True

                    self.pause(
                        "PRIVACY PAUSED - monitor unavailable"
                    )

                if self.pause_request.is_set():

                    self.pause_request.clear()
                    locked = True

                    self.pause("MICROPHONE MUTED")

                if self.resume_request.is_set():

                    self.resume_request.clear()

                    if (
                        external == "CLEAR"
                        and monotonic() - last_seen < 1.0
                    ):

                        locked = False

                    else:
                        print(
                            "Resume blocked: external input active."
                        )

                if external == "CLEAR" and locked:

                    self.set_status(
                        "PRIVACY PAUSED - press M to resume"
                    )

                if (
                    external == "CLEAR"
                    and not locked
                    and self.tracker is None
                    and not self.stop_event.is_set()
                ):

                    self.tracker = SpeechTracker()
                    self.tracker.start()

                    self.set_status("LISTENING")

                if (
                    self.tracker is not None
                    and self.tracker.error
                ):

                    locked = True
                    self.pause("AUDIO ERROR")

        except Exception as error:

            print("Privacy guard error:", error)

        finally:

            self.pause("MICROPHONE DISABLED")

            if self.process.poll() is None:
                self.process.terminate()

            self.process.wait()

    def start(self):

        self.process = subprocess.Popen(
            [
                "./data/processed/bin/mic_activity",
                str(os.getpid())
            ],
            stdout=subprocess.PIPE
        )

        self.worker = Thread(
            target=self.monitor,
            daemon=True
        )

        self.worker.start()

    def toggle(self):

        if self.status == "LISTENING":

            self.pause_request.set()

            if self.tracker is not None:
                self.tracker.stop_event.set()

        else:
            self.resume_request.set()

    def close(self):

        self.stop_event.set()

        if self.tracker is not None:
            self.tracker.stop_event.set()

        if self.worker is not None:
            self.worker.join()
