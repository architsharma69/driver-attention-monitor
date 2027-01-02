## General flow of what the `video_inputs.py` can do
This function takes live video footage from the laptop camera, and on each frame of the video: 
* runs its face landmark detection model, returning the locations of face landmarks
* calculates relative iris position to eye corners, head yaw, pitch and roll angles
* Draws the following overlays onto the frames of the video:
    * Dots to mark selected eye landmarks
    * A line coming out the nose to indicate head angles
    * Head angle and iris position numbers on the top-left

## Goal with milestone 1
The goal of this milestone is to use MediaPipe to source all the required information for our 3 gaze estimation methods: Geometric, Classifier model and pretrained gaze network.

The output of all 3 is the same: a zone for the gaze of the driver. 
* A and C simply produce angles (specifically, angular regions of gaze), which are compared with the predetermined angular regions of the different zones in the car, to deduce which zone the driver's gaze is in.
* B is a classifier which doesnt produce any gaze angles - it is trained to output confidence values in each zone.

An important step in milestone 1 is putting together certain facial landmark information from `MediaPipe` to create new variables - a practice called **feature engineering**. The point is that we can create variables which provide very relevant input data for a classifier model to use. (*For example, if we already know that an estimate of gaze depends on vertical iris position, that should be calculated and passed to the model as one variable, rather than giving it all the eye landmark values and leting it figure it out on its own*)

## OpenCV learnings

*(In the `stream_webcam()` function)*
We use OpenCV here to capture a **video livestream** in a `VideoCapture` object. The point is to perform per-frame actions e.g. 
* Send a frame to the face detection model
* Draw on a frame
* Print some output per frame

While the livestream is open, we tap into it using the `.read()` method of the `VideoCapture` object, which outputs the frames of the allowing us to simply write out our commands line-by-line. In order to actually iterate through the frames, we put this all into a while loop using the bool `cap.isOpened()` as our condition.

*(In the `draw_overlay()` function)*
OpenCV allows us to draw on frames as well. We grab values like the eye landmark positions, head angles etc and draw them onto the frames of the video stream.

This function is called in `stream_webcam()` in the line:
`cv2.imshow("Webcam", draw_overlay(bgr_frame, latest.result))`

## MediaPipe learnings

For this to work, the face landmark model needs to be installed locally (in `models/`).

Applying the model to input data is simple:
* Configure it by creating a `FaceLandmarkerOptions` object and setting all the parameters as needed
* Run it on the frames of the video stream, inside `stream_webcam()`:
    * `face_landmarker.detect_async(mp_image, timestamp_ms)`
* **Important** Returns the model results to a *callback function*: simply pass a custom callback function in its config - everytime it is run, it will execute the callback function and input its results into it.