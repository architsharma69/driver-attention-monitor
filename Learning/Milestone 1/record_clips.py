"""
Record short labelled clips of someone looking at one gaze zone at a time.

Each run is one session, saved in data/recordings/<session>/:
    session.json          details that stay the same all session
    001_road.avi          the original video: not mirrored, nothing drawn on it
    001_road.json         the clip's labels and the time of every frame
"""

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

# Found from this file's location, so clips always go in the folder git ignores
RECORDINGS = Path(__file__).resolve().parents[2] / "data" / "recordings"

# Press the number to record that zone. Left and right are the driver's own.
ZONES = {
    "1": "road",
    "2": "left_mirror",
    "3": "rear_mirror",
    "4": "right_mirror",
    "5": "dashboard",
    "6": "centre_console",
    "7": "phone_lap",
    "8": "other",
}
COUNTDOWN_SECONDS = 2.0

# Colours are blue, green, red in OpenCV
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)


def play_sound(name):
    """Play a Mac system sound, because you won't be looking at the screen."""
    if shutil.which("afplay"):
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{name}.aiff"])


class ClipWriter:
    """Writes one clip. It only gets its final name, and its labels, if it is kept.

    Saving a frame is slow enough to make the camera skip frames, so it happens on a
    background thread. A single worker keeps the frames in order.
    """

    def __init__(self, folder, frame):
        self.folder = folder
        self.pending = folder / "pending.avi"
        self.height, self.width = frame.shape[:2]
        self.start = None
        self.frame_times_ms = []
        # Replay uses frame_times_ms, so the 30 here only affects ordinary video players
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.writer = cv2.VideoWriter(str(self.pending), fourcc, 30, (self.width, self.height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not create {self.pending}")
        self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.writes = []

    def add(self, frame, now):
        if self.start is None:
            self.start = now
        self.writes.append(self.worker.submit(self.writer.write, frame))
        self.frame_times_ms.append(round((now - self.start) * 1000, 1))

    def seconds(self):
        return self.frame_times_ms[-1] / 1000 if self.frame_times_ms else 0.0

    def fps(self):
        seconds = self.seconds()
        return (len(self.frame_times_ms) - 1) / seconds if seconds > 0 else 0.0

    def finish(self):
        """Wait for every frame to be saved, then close the video."""
        self.worker.shutdown(wait=True)
        self.writer.release()
        for write in self.writes:
            write.result()  # raises the error if a frame failed to save

    def keep(self, number, labels):
        name = f"{number:03d}_{labels['zone']}"
        video = self.folder / f"{name}.avi"
        details = {
            "video": video.name,
            **labels,
            "width": self.width,
            "height": self.height,
            "frame_times_ms": self.frame_times_ms,
        }
        self.pending.rename(video)
        (self.folder / f"{name}.json").write_text(json.dumps(details, indent=2))
        return name

    def discard(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.writer.release()
        self.pending.unlink(missing_ok=True)


def draw_status(frame, lines, colour):
    """Return a mirrored copy of the frame with instructions on it. The saved clip is untouched."""
    display = cv2.flip(frame, 1)
    for row, text in enumerate(lines):
        position = (20, 40 + row * 32)
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(display, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return display


def record_session(cap, folder, clip_seconds):
    """Run the recorder until q is pressed. Returns the number of clips kept."""
    state = "ready"  # ready -> countdown -> recording -> review -> ready
    zone = None
    head = "still"
    purpose = "normal"
    clip = None
    countdown_end = 0.0
    kept = 0

    try:
        while True:
            ok, frame = cap.read()
            now = time.monotonic()
            if not ok:
                raise RuntimeError("The camera stopped sending video")

            if state == "countdown" and now >= countdown_end:
                clip = ClipWriter(folder, frame)
                state = "recording"
                play_sound("Tink")
            if state == "recording":
                clip.add(frame, now)
                if clip.seconds() >= clip_seconds:
                    clip.finish()
                    state = "review"
                    play_sound("Glass")

            settings = f"Head: {head}   Clip type: {purpose}"
            if state == "ready":
                colour = GREEN
                lines = [f"Ready. Clips kept: {kept}", settings, "h: head  c: clip type  q: quit"]
                lines += [f"{key}: {name}" for key, name in ZONES.items()]
            elif state == "countdown":
                colour = ORANGE
                lines = [f"Look at: {zone}", f"Starting in {countdown_end - now:.1f}", settings]
            elif state == "recording":
                colour = RED
                lines = [f"Recording: {zone}", f"{clip.seconds():.1f} / {clip_seconds:.1f} s", settings]
            else:
                colour = ORANGE
                lines = [f"Recorded: {zone} at {clip.fps():.0f} FPS", "k: keep   d: discard", settings]
            cv2.imshow("Recorder", draw_status(frame, lines, colour))

            key = chr(cv2.waitKey(1) & 0xFF)
            if key == "q":
                return kept
            if state == "ready":
                if key in ZONES:
                    zone = ZONES[key]
                    countdown_end = now + COUNTDOWN_SECONDS
                    state = "countdown"
                elif key == "h":
                    head = "free" if head == "still" else "still"
                elif key == "c":
                    purpose = "calibration" if purpose == "normal" else "normal"
            elif state == "review":
                if key == "k":
                    kept += 1
                    labels = {"zone": zone, "head": head, "purpose": purpose}
                    print("Kept", clip.keep(kept, labels))
                    clip = None
                    state = "ready"
                elif key == "d":
                    clip.discard()
                    clip = None
                    state = "ready"
    finally:
        # Anything not explicitly kept is removed
        if clip is not None:
            clip.discard()


def nickname(text):
    """The nickname becomes part of a folder name, so only allow simple characters."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        raise argparse.ArgumentTypeError("use only letters, numbers, - and _")
    return text


def parse_arguments():
    parser = argparse.ArgumentParser(description="Record labelled gaze clips")
    parser.add_argument("--driver", type=nickname, required=True, help="a nickname")
    parser.add_argument("--glasses", choices=["none", "clear", "sunglasses"], required=True)
    parser.add_argument("--lighting", required=True, help='for example "daylight" or "lamp"')
    parser.add_argument("--camera-position", required=True, help='for example "laptop"')
    parser.add_argument("--camera", type=int, default=0, help="camera number")
    parser.add_argument("--seconds", type=float, default=5.0, help="length of each clip")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise SystemExit("Could not open the camera. Check its macOS permission.")

        started = datetime.now()
        folder = RECORDINGS / f"{started:%Y-%m-%d_%H-%M-%S}_{args.driver}"
        folder.mkdir(parents=True)
        session = {
            "session": folder.name,
            "driver": args.driver,
            "glasses": args.glasses,
            "lighting": args.lighting,
            "camera_position": args.camera_position,
            "started": started.isoformat(timespec="seconds"),
        }
        (folder / "session.json").write_text(json.dumps(session, indent=2))
        kept = record_session(cap, folder, args.seconds)
        print(f"{kept} clip(s) saved in {folder}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
