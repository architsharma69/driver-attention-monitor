"""
Face landmarker settings, shared so that live video and replay always match.
"""

from pathlib import Path

import mediapipe as mp

MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


def face_landmarker_options(running_mode, result_callback=None):
    """result_callback is only used, and is required, in LIVE_STREAM mode."""
    return mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=running_mode,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        result_callback=result_callback,
    )
