"""NeuroSync body pose perception engine."""

from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path("assets/models/pose_landmarker_lite.task")

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
)


class PoseTracker:

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(MODEL_PATH)

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.detector = (
            mp.tasks.vision.PoseLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    def detect(self, frame):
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

    @staticmethod
    def visible(point):
        return (
            point.visibility is not None
            and point.visibility >= 0.5
            and 0 <= point.x <= 1
            and 0 <= point.y <= 1
        )

    @staticmethod
    def joint_angle(a, b, c):
        first = a - b
        second = c - b

        denominator = (
            np.linalg.norm(first)
            * np.linalg.norm(second)
        )

        if denominator < 1e-8:
            return None

        cosine = np.dot(first, second) / denominator

        return float(
            np.degrees(
                np.arccos(np.clip(cosine, -1, 1))
            )
        )

    def analyze(self, results):

        if not results.pose_landmarks:
            return {}

        points = results.pose_landmarks[0]
        visible = [self.visible(p) for p in points]

        features = {
            "visible_joints": sum(visible)
        }

        if results.pose_world_landmarks:

            world = np.array([
                [p.x, p.y, p.z]
                for p in results.pose_world_landmarks[0]
            ])

            for name, (a, b, c) in {
                "left_elbow": (11, 13, 15),
                "right_elbow": (12, 14, 16),
                "left_knee": (23, 25, 27),
                "right_knee": (24, 26, 28),
            }.items():

                features[name] = (
                    self.joint_angle(
                        world[a], world[b], world[c]
                    )
                    if all(visible[i] for i in (a, b, c))
                    else None
                )

        for name, shoulder, wrist in (
            ("left_arm_raised", 11, 15),
            ("right_arm_raised", 12, 16),
        ):

            features[name] = (
                points[wrist].y < points[shoulder].y
                if visible[shoulder] and visible[wrist]
                else None
            )

        return features

    def draw(self, frame, results):

        height, width = frame.shape[:2]

        for landmarks in results.pose_landmarks:

            points = {
                i: (int(p.x * width), int(p.y * height))
                for i, p in enumerate(landmarks)
                if self.visible(p)
            }

            for a, b in CONNECTIONS:

                if a in points and b in points:
                    cv2.line(
                        frame, points[a], points[b],
                        (255, 200, 0), 2
                    )

            for point in points.values():
                cv2.circle(
                    frame, point, 4, (0, 255, 100), -1
                )

        return frame

    def close(self):
        self.detector.close()


def main():

    tracker = PoseTracker()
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
            features = tracker.analyze(results)

            frame = tracker.draw(frame, results)
            frame = cv2.flip(frame, 1)

            labels = ["NeuroSync | Body Pose"]

            if not features:
                labels.append("Body not detected")

            for name, value in features.items():

                if isinstance(value, float):
                    value = f"{value:.1f} deg"

                elif value is None:
                    value = "Unavailable"

                labels.append(f"{name}: {value}")

            for i, label in enumerate(labels):

                cv2.putText(
                    frame, label,
                    (20, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 100), 2
                )

            cv2.imshow(
                "NeuroSync | Pose Intelligence", frame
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
