"""NeuroSync real-time visual acquisition engine."""

import cv2


def main() -> None:
    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise RuntimeError("Unable to access camera.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        while True:
            success, frame = camera.read()

            if not success:
                raise RuntimeError("Frame acquisition failed.")

            frame = cv2.flip(frame, 1)

            cv2.imshow("NeuroSync | Visual Intelligence", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()