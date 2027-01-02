import time
from collections import deque

import cv2
import mediapipe as mp
from face_calculations import (
    EYES,
    eye_openness,
    eye_points,
    eyelid_points,
    face_direction_line,
    head_angles,
    iris_height,
    iris_ratio,
)

# Colours are blue, green, red in OpenCV
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
BLUE = (255, 100, 0)


class FpsCounter:
    """Measures how often tick() is called, averaged over the last 30 calls."""

    def __init__(self):
        self.times = deque(maxlen=30)
        self.fps = 0.0

    def tick(self):
        self.times.append(time.monotonic())
        elapsed = self.times[-1] - self.times[0]
        if elapsed > 0:
            self.fps = (len(self.times) - 1) / elapsed


class LatestResult:
    """Holds the newest result, because MediaPipe delivers it on another thread."""

    def __init__(self):
        self.result = None
        self.counter = FpsCounter()

    def update(self, result, output_image, timestamp_ms):
        self.result = result
        self.counter.tick()


def draw_overlay(bgr_frame, result, camera_fps, landmarker_fps):
    """Return a mirrored copy of the frame with the eye and head signals drawn on it."""
    height, width = bgr_frame.shape[:2]
    # Mirror only the display: detection needs the original to keep left and right correct
    display = cv2.flip(bgr_frame, 1)

    if result is None or not result.face_landmarks:
        lines = ["No face"]
    else:
        landmarks = result.face_landmarks[0]
        lines = []
        openness = {}
        for name in EYES:
            iris, corner_a, corner_b = eye_points(landmarks, name, width, height)
            for point, colour in ((iris, GREEN), (corner_a, ORANGE), (corner_b, ORANGE)):
                mirrored = (round(width - 1 - point[0]), round(point[1]))
                cv2.circle(display, mirrored, 3, colour, -1)
            ratio = iris_ratio(iris, corner_a, corner_b)
            up = iris_height(iris, corner_a, corner_b)
            lines.append(f"{name}: x={iris[0]:.0f} y={iris[1]:.0f} ratio={ratio:.2f} up={up:+.2f}")

            lid_pairs = eyelid_points(landmarks, name, width, height)
            openness[name] = eye_openness(lid_pairs, corner_a, corner_b)
        lines.append(f"Open: right={openness['Right']:.2f} left={openness['Left']:.2f}")

        if result.facial_transformation_matrixes:
            matrix = result.facial_transformation_matrixes[0]
            yaw, pitch, roll = head_angles(matrix)
            lines.append(f"Head: yaw={yaw:+.0f} pitch={pitch:+.0f} roll={roll:+.0f}")

            line = face_direction_line(landmarks, matrix, width, height)
            start, end = ((round(width - 1 - point[0]), round(point[1])) for point in line)
            cv2.line(display, start, end, BLUE, 3)

    lines.append(f"FPS: camera={camera_fps:.0f} landmarker={landmarker_fps:.0f}")

    for row, text in enumerate(lines):
        position = (20, 40 + row * 35)
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
    return display


def stream_webcam(
    face_landmarker: mp.tasks.vision.FaceLandmarker,
    latest: LatestResult,
    camera_index: int = 0,
):
    """Creates the video stream and runs face_landmarker on it, along with the callback to draw overlays"""
    cap = cv2.VideoCapture(camera_index)
    camera_counter = FpsCounter()
    try:
        while cap.isOpened():
            ok, bgr_frame = cap.read()
            if not ok:
                break
            camera_counter.tick()
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = time.monotonic_ns() // 1_000_000
            face_landmarker.detect_async(mp_image, timestamp_ms)

            # Show the frame; press q in the video window to stop
            display = draw_overlay(
                bgr_frame, latest.result, camera_counter.fps, latest.counter.fps
            )
            cv2.imshow("Webcam", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    latest = LatestResult()
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="models/face_landmarker.task"),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        min_face_detection_confidence = 0.9,
        min_face_presence_confidence = 0.9,
        output_face_blendshapes = True,
        output_facial_transformation_matrixes=True,
        result_callback=latest.update,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        stream_webcam(landmarker, latest)
