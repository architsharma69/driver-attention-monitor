def test_vision_dependencies_import():
    import cv2
    from mediapipe.tasks.python import vision

    import driver_attention  # noqa: F401

    assert hasattr(cv2, "solvePnP")
    assert hasattr(vision, "FaceLandmarker")
