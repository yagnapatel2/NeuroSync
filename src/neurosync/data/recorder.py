"""NeuroSync labeled multimodal sequence recorder."""

import argparse
import re

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

from neurosync.perception.hand_tracker import HandTracker
from neurosync.perception.face_tracker import FaceTracker
from neurosync.perception.pose_tracker import PoseTracker
from neurosync.perception.gaze_tracker import GazeTracker

from neurosync.features.landmark_features import (
    extract_features,
)

from neurosync.temporal.sequence_buffer import (
    TemporalBuffer,
)


LABELS = (
    "idle",
    "open_palm",
    "fist",
    "left_wink",
    "right_wink",
    "arm_raise",
    "palm_left_wink",
)

DATASET_PATH = Path("data/processed/sequences")


def quality_check(sequence, label):

    if sequence.sampled.sum() < 16:
        return False

    mask = sequence.mask

    hand_available = (
        (mask[:, :63].sum(axis=1) >= 45)
        | (mask[:, 63:126].sum(axis=1) >= 45)
    )

    face_available = (
        mask[:, 225:237].sum(axis=1) >= 8
    )

    body_available = (
        mask[:, 126 + 15 * 3]
        | mask[:, 126 + 16 * 3]
    )

    if label in ("open_palm", "fist"):
        required = hand_available

    elif label == "arm_raise":
        required = body_available

    elif label == "palm_left_wink":
        required = hand_available & face_available

    else:
        required = face_available

    return int(required.sum()) >= 12


def save_sequence(sequence, label, session):

    directory = DATASET_PATH / session / label

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / f"{uuid4().hex}.npz"

    timestamps = sequence.timestamps.copy()

    timestamps -= timestamps[
        sequence.sampled
    ][0]

    np.savez_compressed(
        path,
        features=sequence.features,
        mask=sequence.mask,
        timestamps=timestamps,
        sampled=sequence.sampled,
        label=label,
        session=session,
        schema_version=1,
        sample_rate=10.0,
    )

    return path


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--label",
        choices=LABELS,
        required=True,
    )

    parser.add_argument(
        "--session",
        required=True,
    )

    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+", args.session
    ):
        parser.error("Invalid session name.")

    with ExitStack() as stack:

        hand = HandTracker()
        stack.callback(hand.close)

        face = FaceTracker()
        stack.callback(face.close)

        pose = PoseTracker()
        stack.callback(pose.close)

        gaze = GazeTracker()

        memory = TemporalBuffer()

        camera = cv2.VideoCapture(0)

        stack.callback(camera.release)
        stack.callback(cv2.destroyAllWindows)

        if not camera.isOpened():
            raise RuntimeError("Camera unavailable.")

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH, 1280
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT, 720
        )

        capture_at = None
        saved = 0
        status = "C: Calibrate | R: Record"
        auto_pending = args.auto

        try:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                timestamp = perf_counter()

                height, width = frame.shape[:2]

                hands = hand.detect(frame)
                faces = face.detect(frame)
                poses = pose.detect(frame)

                gaze_state, irises = gaze.estimate(
                    faces, width, height
                )

                packet = extract_features(
                    hands,
                    faces,
                    poses,
                    gaze,
                    width,
                    height,
                )

                if auto_pending:
                    memory.clear()
                    capture_at = timestamp + 3.0
                    auto_pending = False
                    print("Automatic recording in 3 seconds.", flush=True)

                if capture_at is not None:

                    if timestamp < capture_at:

                        status = "GET READY"
                        if args.auto and gaze.baseline is None:
                            gaze.calibrate()

                    else:

                        status = "RECORDING"

                        memory.append(timestamp, packet)

                        sequence = memory.window()

                        if sequence is not None:

                            if quality_check(
                                sequence, args.label
                            ):

                                path = save_sequence(
                                    sequence,
                                    args.label,
                                    args.session,
                                )

                                saved += 1
                                status = "SAMPLE SAVED"

                                print("Saved:", path)

                            else:

                                status = "RETRY: LOW COVERAGE"

                                print(
                                    "Sample rejected."
                                )

                            capture_at = None
                            memory.clear()
                            if args.auto:
                                break

                display = cv2.flip(frame, 1)

                labels = [
                    "NeuroSync | Dataset Recorder",
                    f"Action: {args.label}",
                    f"Session: {args.session}",
                    f"Saved this run: {saved}",
                    f"Valid features: {packet.mask.sum()}/242",
                    f"Gaze: {gaze_state}",
                    f"Status: {status}",
                ]

                for i, label in enumerate(labels):

                    cv2.putText(
                        display,
                        label,
                        (20, 35 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 100),
                        2,
                    )

                cv2.putText(
                    display,
                    "C: Calibrate | R: Record | Q: Quit",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )

                cv2.imshow(
                    "NeuroSync | Dataset Recorder",
                    display,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("c"):

                    if capture_at is None:

                        if gaze.calibrate():
                            status = "CALIBRATED"
                        else:
                            status = "KEEP EYES OPEN"

                elif key in (ord("r"), ord("R")):

                    if capture_at is None:
                        memory.clear()
                        capture_at = perf_counter() + 1.0
                        status = "GET READY"
                        print("Recording requested.", flush=True)

                elif key == ord("q"):
                    break

        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
