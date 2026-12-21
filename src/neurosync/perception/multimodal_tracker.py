"""NeuroSync unified multimodal intelligence engine."""

from contextlib import ExitStack
from textwrap import wrap
from neurosync.audio.privacy_guard import PrivacyGuard
from time import perf_counter

import cv2

from neurosync.temporal.sequence_buffer import TemporalBuffer
from neurosync.inference.action_predictor import ActionPredictor

from neurosync.features.landmark_features import extract_features

from neurosync.perception.hand_tracker import (
    HandTracker,
    HAND_CONNECTIONS,
)
from neurosync.perception.face_tracker import FaceTracker
from neurosync.perception.gaze_tracker import GazeTracker
from neurosync.perception.pose_tracker import (
    PoseTracker,
    CONNECTIONS,
)


def draw_landmarks(frame, landmarks, connections,
                   color, visibility=None):

    height, width = frame.shape[:2]

    points = {
        i: (int(p.x * width), int(p.y * height))
        for i, p in enumerate(landmarks)
        if 0 <= p.x <= 1
        and 0 <= p.y <= 1
        and (visibility is None or visibility(i, p))
    }

    for a, b in connections:

        if a in points and b in points:
            cv2.line(
                frame, points[a], points[b],
                color, 2
            )

    for point in points.values():
        cv2.circle(frame, point, 3, color, -1)


def main():

    with ExitStack() as stack:

        speech = None

        try:
            speech = PrivacyGuard()
            stack.callback(speech.close)
            speech.start()
            print("Voice intelligence: ENABLED")

        except Exception as error:
            print("Voice engine unavailable:", error)
            speech = None

        hand = HandTracker()
        stack.callback(hand.close)

        face = FaceTracker()
        stack.callback(face.close)

        gaze = GazeTracker()
        memory = TemporalBuffer()
        predictor = ActionPredictor()

        action = "calibrate_first"
        score = None
        last_prediction = 0.0

        pose = PoseTracker()
        stack.callback(pose.close)

        camera = cv2.VideoCapture(0)
        stack.callback(camera.release)
        stack.callback(cv2.destroyAllWindows)

        if not camera.isOpened():
            raise RuntimeError("Camera unavailable.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps = 0.0
        frame_id = 0
        previous_time = perf_counter()

        try:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                frame_id += 1
                start = perf_counter()

                height, width = frame.shape[:2]

                # Run perception on the same source frame.

                hands = hand.detect(frame)
                faces = face.detect(frame)
                poses = pose.detect(frame)

                face_state = face.analyze(faces)
                pose_state = pose.analyze(poses)

                gaze_state, irises = gaze.estimate(
                    faces, width, height
                )

                packet = extract_features(
                    hands, faces, poses, gaze,
                    width, height
                )

                memory.append(start, packet)
                sequence = memory.window()

                if gaze.baseline is None:
                    predictor.reset()
                    action, score = "calibrate_first", None

                elif sequence is None:
                    predictor.reset()
                    action, score = "warming_up", None

                elif not packet.mask.any():
                    predictor.reset()
                    action, score = "no_input", None

                elif start - last_prediction >= 0.2:

                    action, score = predictor.predict(
                        sequence.features,
                        sequence.mask,
                    )

                    last_prediction = start

                processing_ms = (
                    perf_counter() - start
                ) * 1000

                display = frame.copy()

                # Body skeleton, excluding facial points.

                for landmarks in poses.pose_landmarks:

                    draw_landmarks(
                        display,
                        landmarks,
                        CONNECTIONS,
                        (255, 200, 0),
                        lambda i, p: i >= 11
                        and pose.visible(p),
                    )

                # Hand skeleton.

                for landmarks in hands.hand_landmarks:

                    draw_landmarks(
                        display,
                        landmarks,
                        HAND_CONNECTIONS,
                        (0, 255, 100),
                    )

                # Only visible, open-eye iris markers.

                for iris in irises:

                    cv2.circle(
                        display,
                        tuple(iris.astype(int)),
                        5,
                        (0, 255, 255),
                        -1,
                    )

                display = cv2.flip(display, 1)

                now = perf_counter()

                current_fps = 1.0 / max(
                    now - previous_time, 1e-6
                )

                fps = (
                    current_fps if frame_id == 1
                    else fps * 0.90 + current_fps * 0.10
                )

                previous_time = now

                labels = [
                    "NeuroSync | Unified Intelligence",
                    f"FPS: {fps:.1f}",
                    f"Processing: {processing_ms:.1f} ms",
                    f"Hands: {len(hands.hand_landmarks)}",
                    f"Faces: {len(faces.face_landmarks)}",
                    f"Gaze: {gaze_state}",
                    f"Blinks: {face.blink_count}",
                    f"Body joints: {pose_state.get('visible_joints', 0)}/33",
                ]

                if face_state:

                    labels.append(
                        f"Mouth open: {face_state['mouth_open']}"
                    )

                labels.append(
                    f'Valid features: {packet.mask.sum()}/{len(packet.vector)}'
                )

                labels.append(
                    'Temporal: WARMING UP'
                    if sequence is None
                    else f'Temporal: {sequence.sampled.sum()}/20 samples'
                )

                labels.append(
                    f"Action: {action.replace('_', ' ').upper()}"
                )

                if score is not None:
                    labels.append(
                        f"Action score: {score:.1%}"
                    )

                overlay = display.copy()

                cv2.rectangle(
                    overlay,
                    (10, 10),
                    (440, 28 + len(labels) * 28),
                    (15, 15, 15),
                    -1,
                )

                display = cv2.addWeighted(
                    overlay, 0.70, display, 0.30, 0
                )

                for index, label in enumerate(labels):

                    cv2.putText(
                        display,
                        label,
                        (20, 32 + index * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 100),
                        2,
                    )

                cv2.putText(
                    display,
                    "C: Calibrate | M: Mic | Q: Quit",
                    (20, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )

                if speech is None:
                    caption = "Microphone unavailable"

                elif speech.status != "LISTENING":
                    caption = speech.status

                elif speech.transcript:
                    caption = "Transcript: " + speech.transcript

                else:
                    caption = "Listening..."

                caption = caption.encode(
                    "ascii", "replace"
                ).decode("ascii")

                lines = wrap(
                    caption,
                    width=max(20, width // 15)
                )[-3:]

                top = height - 50 - len(lines) * 28

                cv2.rectangle(
                    display,
                    (10, top),
                    (width - 10, height - 42),
                    (20, 20, 20),
                    -1
                )

                for i, line in enumerate(lines):

                    cv2.putText(
                        display,
                        line,
                        (20, top + 25 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2
                    )

                cv2.imshow(
                    "NeuroSync | Multimodal Intelligence",
                    display,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("c"):

                    if gaze.calibrate():
                        memory.clear()
                        predictor.reset()
                        last_prediction = 0.0
                        print("Gaze calibration successful.")
                    else:
                        print("Keep both eyes open.")

                elif key == ord("m"):

                    if speech is not None:
                        speech.toggle()

                elif key == ord("q"):
                    break

        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
