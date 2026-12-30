## Cold Start Summary

### Context
The user is exploring a small personal project to build an in-car driver-attentiveness monitor. A compact dashboard-mounted camera, potentially a Raspberry Pi camera, would observe the driver's face. Computer vision would determine whether the driver's eyes are directed toward the road, and an audible alarm would activate if the driver looks away for longer than a configurable threshold while the vehicle is moving. The discussion has so far focused on designing the computer-vision workflow rather than implementing hardware or code.

### User Goals and Reasoning
The user wants a practical system that can recognize sustained off-road attention rather than merely detect a face or eyes. They are evaluating whether to use an existing eye-detection or gaze-estimation model, fine-tune one with footage of the small group of people who drive their car, or build a model from scratch. Their proposed personalization is motivated by the limited number of regular drivers. They have not yet decided how much custom machine learning they want to undertake, nor specified a Raspberry Pi model, camera, performance target, or budget.

### Key Progress and Decisions
The assistant recommended starting with pretrained computer vision rather than training a full model from scratch. The proposed pipeline is camera capture, face and facial-landmark detection, head-pose and eye-orientation estimation, gaze classification, temporal distraction detection, and audible alerts. MediaPipe Face Landmarker was suggested for facial and iris landmarks; OpenCV and geometric methods could estimate head pose and approximate gaze direction. Head orientation must be considered alongside iris position, because pupil position alone cannot establish where a driver is looking.

A key distinction was drawn between **driver-specific calibration** and **model fine-tuning**. Calibration would collect labelled observations of drivers looking toward known targets, such as the road, mirrors, dashboard, and centre console, then map model outputs to gaze categories. This is a simpler starting point than collecting ground-truth gaze data and retraining a neural network. A rule-based temporal state machine was proposed for the initial alert logic. These are recommendations, not decisions explicitly confirmed by the user.

### Open Threads and Next Actions
- Clarify whether the priority is a working device, experimentation with machine learning, or both.
- Prototype live facial-landmark detection and gaze classification on a laptop before deploying to a Raspberry Pi.
- Choose between geometric gaze estimation and a pretrained gaze-estimation network; test whether personalized calibration materially improves accuracy.
- Define meaningful gaze categories, permissible mirror checks, distraction durations, and handling of uncertain or missing observations.
- Evaluate different drivers, seating positions, glasses, daylight, darkness, and camera placement; consider infrared imaging for nighttime use.
- Later integrate vehicle-motion detection (such as GPS or compatible read-only OBD-II data) and a buzzer, with stationary and recorded-footage testing before any controlled in-car evaluation.

### Continuation Guidance
Resume by asking which aspect the user most wants to develop next: the computer-vision prototype, model comparison and personalization, or deployment hardware. Keep the distinction between detecting eyes, estimating gaze, and judging attentiveness explicit, and treat the system as an experimental aid rather than a validated safety device.
