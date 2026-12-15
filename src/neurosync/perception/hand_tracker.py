"""NeuroSync real-time hand perception engine."""

from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path("assets/models/hand_landmarker.task")

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class HandTracker:
    """Real-time hand detection and landmark extraction."""

    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    def detect(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        timestamp = max(
            monotonic_ns() // 1_000_000,
            self.last_timestamp + 1,
        )

        self.last_timestamp = timestamp

        return self.detector.detect_for_video(
            image, timestamp
        )

    def draw(self, frame: np.ndarray, results):
        height, width = frame.shape[:2]

        for index, landmarks in enumerate(
            results.hand_landmarks
        ):
            points = [
                (
                    int(landmark.x * width),
                    int(landmark.y * height),
                )
                for landmark in landmarks
            ]

            for start, end in HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (255, 200, 0),
                    2,
                )

            for point in points:
                cv2.circle(
                    frame, point, 4, (0, 255, 100), -1
                )

            category = results.handedness[index][0]

            label = (
                f"{category.category_name} | "
                f"{category.score:.2f}"
            )

            x, y = points[0]

            cv2.putText(
                frame,
                label,
                (max(0, x), max(20, y - 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 100),
                2,
            )

        return frame

    def close(self) -> None:
        self.detector.close()


def main() -> None:
    tracker = HandTracker()
    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        while True:
            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            results = tracker.detect(frame)
            frame = tracker.draw(frame, results)

            cv2.putText(
                frame,
                f"Hands: {len(results.hand_landmarks)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 100),
                2,
            )

            cv2.imshow(
                "NeuroSync | Hand Perception",
                frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
