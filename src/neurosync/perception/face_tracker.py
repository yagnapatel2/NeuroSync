"""NeuroSync real-time facial perception engine."""

from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np


MODEL_PATH = Path("assets/models/face_landmarker.task")


class FaceTracker:
    """Real-time facial landmarks and movement detection."""

    def __init__(self) -> None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )

        self.detector = (
            mp.tasks.vision.FaceLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1
        self.blink_count = 0
        self.eyes_closed = False
        self.mouth_open = False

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

    def analyze(self, results) -> dict:
        """Convert blendshape scores into movement states."""

        if not results.face_blendshapes:
            self.eyes_closed = False
            self.mouth_open = False
            return {}

        scores = {
            category.category_name: category.score
            for category in results.face_blendshapes[0]
        }

        left_eye = scores.get("eyeBlinkLeft", 0.0)
        right_eye = scores.get("eyeBlinkRight", 0.0)

        blink_score = min(left_eye, right_eye)

        # Hysteresis prevents repeated blink counting.
        if blink_score > 0.55:
            self.eyes_closed = True

        elif blink_score < 0.30 and self.eyes_closed:
            self.blink_count += 1
            self.eyes_closed = False

        jaw_score = scores.get("jawOpen", 0.0)

        # Separate opening and closing thresholds.
        if jaw_score > 0.40:
            self.mouth_open = True

        elif jaw_score < 0.25:
            self.mouth_open = False

        smile_score = (
            scores.get("mouthSmileLeft", 0.0)
            + scores.get("mouthSmileRight", 0.0)
        ) / 2

        return {
            "blink_count": self.blink_count,
            "eyes_closed": self.eyes_closed,
            "mouth_open": self.mouth_open,
            "smile_score": smile_score,
        }

    def draw(self, frame: np.ndarray, results):
        height, width = frame.shape[:2]

        for landmarks in results.face_landmarks:
            for landmark in landmarks:
                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame, (x, y),
                    1, (0, 255, 100), -1
                )

        return frame

    def close(self) -> None:
        self.detector.close()


def main() -> None:
    tracker = FaceTracker()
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

            results = tracker.detect(frame)
            states = tracker.analyze(results)

            frame = tracker.draw(frame, results)
            frame = cv2.flip(frame, 1)

            labels = [
                f"Faces: {len(results.face_landmarks)}",
                f"Blinks: {tracker.blink_count}",
            ]

            if states:
                labels.extend([
                    f"Eyes closed: {states['eyes_closed']}",
                    f"Mouth open: {states['mouth_open']}",
                    f"Smile score: {states['smile_score']:.2f}",
                ])

            for index, label in enumerate(labels):
                cv2.putText(
                    frame,
                    label,
                    (20, 35 + index * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 100),
                    2,
                )

            cv2.imshow(
                "NeuroSync | Face Perception",
                frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()