"""
Calculations on MediaPipe face results. No camera or drawing code here.

Points are in pixels of the original (unmirrored) image.
"""

import numpy as np

# Landmark numbers: (iris centre, eye corner on image left, eye corner on image right)
# "Right" and "Left" mean the driver's own eyes, so the right eye is on the image's left
EYES = {
    "Right": (468, 33, 133),
    "Left": (473, 362, 263),
}
# Two (upper lid, lower lid) landmark pairs per eye
EYELIDS = {
    "Right": ((160, 144), (158, 153)),
    "Left": ((385, 380), (387, 373)),
}
NOSE_TIP = 1


def landmark_to_pixels(landmark, width, height):
    """Landmarks are fractions of the image size, so convert to pixels."""
    return np.array([landmark.x * width, landmark.y * height])


def eye_points(landmarks, eye, width, height):
    """Return the iris centre and both eye corners for the "Right" or "Left" eye."""
    return tuple(landmark_to_pixels(landmarks[i], width, height) for i in EYES[eye])


def iris_ratio(iris, corner_a, corner_b):
    """How far along the line from corner_a to corner_b the iris sits (0 to 1)."""
    eye = corner_b - corner_a
    return float(np.dot(iris - corner_a, eye) / np.dot(eye, eye))


def iris_height(iris, corner_a, corner_b):
    """How far the iris sits above (+) or below (-) the line between the eye corners.

    Measured as a fraction of the eye's width. The corners are used instead of the
    eyelids because the eyelids move with the iris when looking up or down.
    """
    eye = corner_b - corner_a
    # Perpendicular to the eye line, pointing up the face (image y runs downwards)
    up = np.array([eye[1], -eye[0]])
    return float(np.dot(iris - corner_a, up) / np.dot(eye, eye))


def eyelid_points(landmarks, eye, width, height):
    """Return two (upper lid, lower lid) point pairs for the "Right" or "Left" eye."""
    return [
        tuple(landmark_to_pixels(landmarks[i], width, height) for i in pair)
        for pair in EYELIDS[eye]
    ]


def eye_openness(lid_pairs, corner_a, corner_b):
    """Average gap between the eyelids, as a fraction of the eye's width (near 0 = closed)."""
    gaps = [np.linalg.norm(upper - lower) for upper, lower in lid_pairs]
    return float(np.mean(gaps) / np.linalg.norm(corner_b - corner_a))


def head_angles(matrix):
    """Return head yaw, pitch and roll in degrees, from the driver's point of view.

    yaw:   + turned to their left,           - turned to their right
    pitch: + looking up,                     - looking down
    roll:  + tilted to their left shoulder,  - tilted to their right shoulder
    """
    # The matrix's axes are x = image right, y = up, z = towards the camera
    rotation = np.asarray(matrix)[:3, :3]
    # The third column is the direction the face points
    x, y, z = rotation[:, 2]
    yaw = np.degrees(np.arctan2(x, z))
    pitch = np.degrees(np.arcsin(np.clip(y, -1, 1)))
    roll = -np.degrees(np.arctan2(rotation[1, 0], rotation[1, 1]))
    return float(yaw), float(pitch), float(roll)


def face_direction_line(landmarks, matrix, width, height):
    """Return the start and end of a line from the nose in the direction the face points."""
    nose = landmark_to_pixels(landmarks[NOSE_TIP], width, height)
    # Image y runs downwards but the matrix's y runs upwards, so flip it
    direction = np.array([matrix[0, 2], -matrix[1, 2]])
    return nose, nose + direction * width * 0.2


def face_signals(result, width, height):
    """Return every signal for one frame as a dictionary, or None if no face was found."""
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return None
    landmarks = result.face_landmarks[0]
    signals = {}
    for eye in EYES:
        iris, corner_a, corner_b = eye_points(landmarks, eye, width, height)
        lid_pairs = eyelid_points(landmarks, eye, width, height)
        name = eye.lower()
        signals[f"{name}_ratio"] = iris_ratio(iris, corner_a, corner_b)
        signals[f"{name}_up"] = iris_height(iris, corner_a, corner_b)
        signals[f"{name}_open"] = eye_openness(lid_pairs, corner_a, corner_b)
    yaw, pitch, roll = head_angles(result.facial_transformation_matrixes[0])
    signals.update(yaw=yaw, pitch=pitch, roll=roll)
    return signals


def typical_and_spread(values):
    """Return the median, and half the width of the range holding the middle 80% of values.

    Unlike an average, these are barely affected by a few odd frames such as blinks.
    """
    low, middle, high = np.percentile(values, [10, 50, 90])
    return float(middle), float((high - low) / 2)
