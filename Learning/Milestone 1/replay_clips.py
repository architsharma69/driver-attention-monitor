"""
Run recorded clips through the same calculations as the live video.

Every frame is processed in order with its recorded time, so results are repeatable.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
from face_calculations import face_signals, typical_and_spread
from landmarker_settings import face_landmarker_options
from video_inputs import draw_overlay

RECORDINGS = Path(__file__).resolve().parents[2] / "data" / "recordings"


def load_clips(session):
    """Return (labels, video path) for every clip in a session folder."""
    clips = []
    for path in sorted(session.glob("[0-9]*.json")):
        labels = json.loads(path.read_text())
        clips.append((labels, session / labels["video"]))
    return clips


def replay(labels, video):
    """Yield (time in ms, frame, MediaPipe result) for every frame of one clip."""
    # A new landmarker for each clip, so nothing carries over from the previous one
    options = face_landmarker_options(mp.tasks.vision.RunningMode.VIDEO)
    cap = cv2.VideoCapture(str(video))
    frames_read = 0
    last_ms = -1
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            for recorded_ms in labels["frame_times_ms"]:
                ok, bgr_frame = cap.read()
                if not ok:
                    break
                frames_read += 1
                # MediaPipe needs whole milliseconds that always increase
                last_ms = max(round(recorded_ms), last_ms + 1)
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                yield recorded_ms, bgr_frame, landmarker.detect_for_video(mp_image, last_ms)
    finally:
        cap.release()
    if frames_read != len(labels["frame_times_ms"]):
        raise RuntimeError(f"{video.name} has fewer frames than its labels say")


def clip_signals(labels, video):
    """Return the signals for every frame of a clip (None where no face was found)."""
    return [
        face_signals(result, labels["width"], labels["height"])
        for _, _, result in replay(labels, video)
    ]


def print_summary(labels, frames):
    """Print each signal's typical value and spread over one clip."""
    found = [signals for signals in frames if signals is not None]
    print(f"\n{labels['video']}  head {labels['head']}, {labels['purpose']}")
    print(f"  face found in {len(found)} of {len(frames)} frames")
    if not found:
        return
    for name in found[0]:
        middle, spread = typical_and_spread([signals[name] for signals in found])
        digits = 1 if name in ("yaw", "pitch", "roll") else 3
        print(f"  {name:<12} {middle:+8.{digits}f}  ± {spread:.{digits}f}")


def show_clip(labels, video):
    """Play a clip at its recorded speed with the overlay. Returns False if q was pressed."""
    times = labels["frame_times_ms"]
    fps = 1000 * (len(times) - 1) / times[-1] if times[-1] > 0 else 0
    start = time.monotonic()
    for recorded_ms, bgr_frame, result in replay(labels, video):
        cv2.imshow("Replay", draw_overlay(bgr_frame, result, fps, fps))
        wait_ms = recorded_ms - (time.monotonic() - start) * 1000
        if cv2.waitKey(max(1, round(wait_ms))) & 0xFF == ord("q"):
            return False
    return True


def parse_arguments():
    parser = argparse.ArgumentParser(description="Replay recorded clips")
    parser.add_argument("session", nargs="?", help="session folder name (default: the latest)")
    parser.add_argument("--show", action="store_true", help="play the clips with the overlay")
    parser.add_argument("--check", action="store_true", help="confirm two replays match exactly")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    sessions = sorted(path.parent for path in RECORDINGS.glob("*/session.json"))
    if args.session:
        sessions = [path for path in sessions if path.name == args.session]
    if not sessions:
        raise SystemExit("No matching session found in data/recordings")
    session = sessions[-1]
    clips = load_clips(session)
    print(f"Session {session.name}: {len(clips)} clip(s)")

    try:
        for labels, video in clips:
            if args.show:
                if not show_clip(labels, video):
                    break
                continue
            frames = clip_signals(labels, video)
            print_summary(labels, frames)
            if args.check:
                same = frames == clip_signals(labels, video)
                print("  repeat check:", "identical" if same else "DIFFERENT")
    finally:
        cv2.destroyAllWindows()
