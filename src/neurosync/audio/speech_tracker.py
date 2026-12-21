"""NeuroSync speech intelligence engine."""

from threading import Thread, Event
from queue import Queue, Empty, Full
from math import gcd
from time import sleep

import mlx_whisper
import sounddevice as sd
import numpy as np

from scipy.signal import resample_poly


class SpeechTracker:

    def __init__(self):
        device = sd.query_devices(kind="input")
        self.rate = int(device["default_samplerate"])

        self.queue = Queue(maxsize=100)
        self.stop_event = Event()
        self.transcript = ""
        self.error = None
        self.stream = None
        self.worker = None

    def callback(self, indata, frames, time_info, status):

        if self.stop_event.is_set():
            return

        block = indata[:, 0].copy()

        try:
            self.queue.put_nowait(block)
        except Full:
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(block)
            except (Empty, Full):
                pass

    def decode(self, chunks):

        if self.stop_event.is_set():
            return

        from time import perf_counter

        started = perf_counter()

        audio = np.concatenate(chunks)

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model_path,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.45,
            logprob_threshold=-0.8,
            verbose=None
        )

        text = result["text"].strip()

        if not any(char.isalnum() for char in text):
            return

        import re

        words = re.findall(r"\b[\w']+\b", text.casefold())

        repetitive = any(
            words[i:i+n] * 5 == words[i:i+5*n]
            for n in range(1, 5)
            for i in range(len(words) - 5*n + 1)
        )

        if repetitive:
            print("Rejected: repetitive transcription", flush=True)
            return

        segments = result.get("segments", [])

        if segments and all(
            segment.get("no_speech_prob", 0) >= 0.60
            for segment in segments
        ):
            return

        if self.stop_event.is_set():
            return

        self.transcript = text

        elapsed = perf_counter() - started

        print("Speech:", text, flush=True)
        print(f"Decode latency: {elapsed:.2f}s", flush=True)

    def process(self):

        import webrtcvad
        from collections import deque
        from huggingface_hub import snapshot_download

        vad = webrtcvad.Vad(3)

        pre_roll = deque(maxlen=3)

        chunks = []
        speaking = False
        silence_samples = 0
        total_samples = 0
        voiced_frames = 0

        factor = gcd(self.rate, 16000)

        try:
            self.model_path = snapshot_download(
                repo_id="mlx-community/whisper-base.en-mlx",
                local_files_only=True
            )

            print(
                "Calibrating microphone. Remain quiet for 2 seconds.",
                flush=True
            )

            noise_levels = []

            while (
                len(noise_levels) < 20
                and not self.stop_event.is_set()
            ):
                try:
                    block = self.queue.get(timeout=0.1)
                except Empty:
                    continue

                noise_levels.append(
                    float(np.sqrt(np.mean(block ** 2)))
                )

            if not noise_levels:
                return

            noise_floor = float(
                np.percentile(noise_levels, 90)
            )

            noise_gate = max(0.004, noise_floor * 3.0)

            print(f"Noise floor: {noise_floor:.5f}")
            print(f"Speech threshold: {noise_gate:.5f}")
            print("Calibration completed. You may speak now.")

            vad = webrtcvad.Vad(3)

            while not self.stop_event.is_set():

                try:
                    block = self.queue.get(timeout=0.1)

                except Empty:
                    continue

                audio = resample_poly(
                    block,
                    16000 // factor,
                    self.rate // factor
                ).astype(np.float32)

                pcm = np.clip(
                    audio * 32768,
                    -32768,
                    32767
                ).astype("<i2")

                votes = 0

                for i in range(0, len(pcm) - 319, 320):

                    frame = pcm[i:i + 320]

                    if vad.is_speech(frame.tobytes(), 16000):
                        votes += 1

                rms = np.sqrt(np.mean(audio ** 2))

                voice = votes >= 3 and rms >= noise_gate

                if not speaking:

                    pre_roll.append(audio)

                    if not voice:
                        continue

                    speaking = True
                    chunks = list(pre_roll)
                    voiced_frames = votes
                    total_samples = sum(
                        len(item) for item in chunks
                    )
                    silence_samples = 0
                    pre_roll.clear()

                    continue

                chunks.append(audio)
                total_samples += len(audio)

                if voice:
                    silence_samples = 0
                    voiced_frames += votes
                else:
                    silence_samples += len(audio)

                if (
                    silence_samples >= 8000
                    or total_samples >= 400000
                ):

                    if voiced_frames >= 12:
                        self.decode(chunks)

                    chunks = []
                    speaking = False
                    silence_samples = 0
                    total_samples = 0
                    voiced_frames = 0
                    pre_roll.clear()

        except Exception as error:
            self.error = str(error)
            print("Speech error:", error, flush=True)

    def start(self):

        self.stream = sd.InputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            blocksize=max(1, self.rate // 10),
            callback=self.callback
        )

        self.stream.start()

        self.worker = Thread(
            target=self.process,
            daemon=True
        )

        self.worker.start()

    def close(self):

        self.stop_event.set()

        if self.stream is not None:
            self.stream.close()

        if self.worker is not None:
            self.worker.join()


def main():

    tracker = SpeechTracker()

    try:
        tracker.start()

        print("NeuroSync Voice Intelligence")
        print("=" * 40)
        print("Listening... Press Ctrl+C to stop.")

        while tracker.error is None:
            sleep(0.2)

    except KeyboardInterrupt:
        pass

    finally:
        tracker.close()


if __name__ == "__main__":
    main()
