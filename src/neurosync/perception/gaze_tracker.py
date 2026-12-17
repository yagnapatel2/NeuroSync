"""NeuroSync adaptive eye gaze and wink perception."""

from collections import deque

import cv2
import numpy as np

from neurosync.perception.face_tracker import FaceTracker


LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


class GazeTracker:

    def __init__(self):
        self.history = deque(maxlen=10)

        self.baseline = None
        self.left_ear_baseline = None
        self.right_ear_baseline = None

        self.left_closed = False
        self.right_closed = False

        self.gaze_threshold = 0.055

    @staticmethod
    def eye_aspect_ratio(points, indices):
        p1, p2, p3, p4, p5, p6 = points[list(indices)]

        horizontal = np.linalg.norm(p1 - p4)

        if horizontal < 8:
            return None

        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)

        return float(
            (vertical_1 + vertical_2)
            / (2.0 * horizontal)
        )

    @staticmethod
    def iris_ratio(points, start, end, iris):
        axis = points[end] - points[start]
        denominator = np.dot(axis, axis)

        if denominator < 1e-8:
            return None

        displacement = points[iris] - points[start]

        return float(
            np.dot(displacement, axis) / denominator
        )

    @staticmethod
    def is_closed(ear, blink_score, previous, baseline):

        close_threshold = (
            baseline * 0.65
            if baseline is not None
            else 0.12
        )

        open_threshold = (
            baseline * 0.80
            if baseline is not None
            else 0.16
        )

        if previous:
            return not (
                ear > open_threshold
                and blink_score < 0.30
            )

        return (
            ear < close_threshold
            or blink_score > 0.45
        )

    def estimate(self, results, width, height):

        if not results.face_landmarks:
            self.history.clear()
            self.left_closed = False
            self.right_closed = False
            return "FACE NOT DETECTED", []

        landmarks = results.face_landmarks[0]

        if len(landmarks) < 478:
            self.history.clear()
            return "LANDMARKS UNAVAILABLE", []

        points = np.array([
            [point.x * width, point.y * height]
            for point in landmarks
        ])

        scores = {}

        if results.face_blendshapes:
            scores = {
                item.category_name: item.score
                for item in results.face_blendshapes[0]
            }

        left_ear = self.eye_aspect_ratio(
            points, LEFT_EYE
        )

        right_ear = self.eye_aspect_ratio(
            points, RIGHT_EYE
        )

        if left_ear is None or right_ear is None:
            self.history.clear()
            return "EYE SIGNAL UNAVAILABLE", []

        self.left_closed = self.is_closed(
            left_ear,
            scores.get("eyeBlinkLeft", 0.0),
            self.left_closed,
            self.left_ear_baseline,
        )

        self.right_closed = self.is_closed(
            right_ear,
            scores.get("eyeBlinkRight", 0.0),
            self.right_closed,
            self.right_ear_baseline,
        )

        # Only display markers on open eyes.
        visible_irises = []

        if not self.left_closed:
            visible_irises.append(points[473])

        if not self.right_closed:
            visible_irises.append(points[468])

        # Pause gaze prediction during eye closure.
        if self.left_closed and self.right_closed:
            self.history.clear()
            return "EYES CLOSED", []

        if self.left_closed:
            self.history.clear()
            return "LEFT WINK", visible_irises

        if self.right_closed:
            self.history.clear()
            return "RIGHT WINK", visible_irises

        # Estimate gaze only when both eyes are open.
        first_eye = self.iris_ratio(
            points, 33, 133, 468
        )

        second_eye = self.iris_ratio(
            points, 362, 263, 473
        )

        if first_eye is None or second_eye is None:
            self.history.clear()
            return "GAZE UNAVAILABLE", []

        gaze = (first_eye + second_eye) / 2

        self.history.append(
            (gaze, left_ear, right_ear)
        )

        smoothed = float(
            np.median([sample[0] for sample in self.history])
        )

        if self.baseline is None:
            return "PRESS C TO CALIBRATE", visible_irises

        delta = smoothed - self.baseline

        if delta > self.gaze_threshold:
            direction = "LEFT"

        elif delta < -self.gaze_threshold:
            direction = "RIGHT"

        else:
            direction = "CENTER"

        return direction, visible_irises

    def calibrate(self):

        if len(self.history) < 5:
            return False

        samples = np.array(self.history)

        self.baseline = float(np.median(samples[:, 0]))
        self.left_ear_baseline = float(np.median(samples[:, 1]))
        self.right_ear_baseline = float(np.median(samples[:, 2]))

        return True


def main():

    face_tracker = FaceTracker()
    gaze_tracker = GazeTracker()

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

            height, width = frame.shape[:2]

            results = face_tracker.detect(frame)

            direction, visible_irises = (
                gaze_tracker.estimate(
                    results, width, height
                )
            )

            for iris in visible_irises:

                center = tuple(iris.astype(int))

                cv2.circle(
                    frame,
                    center,
                    5,
                    (0, 255, 100),
                    -1,
                )

            frame = cv2.flip(frame, 1)

            color = (
                (0, 255, 100)
                if direction in ("LEFT", "RIGHT", "CENTER")
                else (0, 180, 255)
            )

            cv2.putText(
                frame,
                f"State: {direction}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

            cv2.putText(
                frame,
                "C: Calibrate | Q: Quit",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
            )

            cv2.imshow(
                "NeuroSync | Adaptive Eye Intelligence",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("c"):
                if gaze_tracker.calibrate():
                    print("Personalized calibration successful.")
                else:
                    print("Look straight with both eyes open.")

            elif key == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:
        camera.release()
        face_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
