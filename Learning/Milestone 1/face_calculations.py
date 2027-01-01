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
