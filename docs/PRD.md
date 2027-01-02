# PRD: Driver Attention Monitor

Status: draft v0.3, 2027-01-02

## 1. Purpose

Build an in-car camera system that estimates where the driver is looking and sounds an alarm when they look away from the road for too long while the car is moving.

**The main goal is learning.** The project compares three ways of estimating gaze, on the same data, to understand what each adds. A working device is the second goal.

This is an experimental aid. It is not a validated safety device and must not be relied on as one.

## 2. Users

A small, known group of people who regularly drive one car. This makes a short calibration per driver practical.

## 3. Scope

**In scope**
- Classify gaze into eight zones: road, left mirror, rear mirror, right mirror, dashboard, centre console, phone/lap, other
- Report `unknown` when the face or eyes cannot be read reliably
- Per-driver calibration
- Geometric, classifier and gaze-network methods, evaluated on the same recordings
- Distraction timer and audible alarm
- Later: Raspberry Pi deployment and vehicle-motion detection

**Out of scope**
- Training a gaze model from scratch
- Controlling the vehicle in any way
- Supporting arbitrary drivers without calibration
- Detecting mental distraction while the eyes are on the road
- Cloud processing

## 4. How it works

```
camera -> face landmarks -> gaze method -> zone -> attention timer -> alarm
                                                         ^
                                                  vehicle moving?
```

| | A. Geometric | B. Classifier | C. Gaze network |
|---|---|---|---|
| Input | Head pose + iris position | Engineered features (see below) | Face image |
| Output | Gaze angles | Zone | Gaze angles |
| Getting a zone | Calibrated angle thresholds | Direct | Same thresholds as A, or a small classifier |

Methods are built in the order A, B, C. They share one interface, so the timer and evaluation code do not depend on the method used.

### Zones

All three methods end in the same eight zones, so they can be compared directly. Left and right are the driver's own.

- **A and C** estimate one gaze angle (yaw and pitch) per frame. Each zone except `other` is a region of angles, set from the calibration clips. The region containing the angle gives the zone, and an angle outside every region is `other`.
- **B** predicts the zone directly, trained on labelled clips.
- `other` has no fixed direction, so its clips should cover several different places. Results for it are reported separately.

For the alarm, zones reduce to three groups: road, mirrors (longer limit) and off-road (everything else).

### Calibration

Calibration adapts a method to one driver, seat and camera position, using short clips of the driver looking at each zone. It is repeated at the start of every session, and its clips are never used for scoring.

| Method | What calibration sets |
|---|---|
| **A. Geometric** | The region of angles for each zone: the centre from the typical angle, the width from the spread |
| **B. Classifier** | The driver's "looking at road" baseline, used to turn signals into changes from that baseline |
| **C. Gaze network** | A correction for the network's error on this driver, then zone regions as in A |

**Baseline.** For each signal, the baseline is the median over the session's road calibration clips. It stays fixed for the session; it is not the change from the previous frame.
- Iris position and head angles: current value minus baseline.
- Eye openness: current value divided by baseline, because people's eyes open by different amounts.

**Error margin.** This is how far off one angle may be, and it is separate from a zone's region. It is measured with the dot test and from the spread in the clips. An angle whose margin covers two regions gets low confidence.

**Known limit.** A baseline corrects a constant offset. It does not correct a difference in scale, such as one driver's iris signal moving less for the same glance. If that matters, also fit a scale using the other zones' calibration clips.

**Evidence**

| Choice | Support |
|---|---|
| Correct a per-person offset | Strong. A gaze network's error was found to be mostly constant for each person, and correcting it from about 9 images cut error by up to 35.6% [1]. Predicting gaze differences from reference images also worked well [2] |
| Use "looking at road" as the baseline | Moderate. Used in an on-road study, which took it from the first 120 s of driving [3]. The same lead author later normalised within each frame instead, which needs no calibration [4] |
| Use known zones as calibration points | Moderate. Several driver-gaze systems do this [5] |
| Scale openness by the driver's own value | Limited. One small preprint improved from 91.7% to 93.2% with personal thresholds [6] |
| Fit a scale as well as an offset | Mixed. A linear fit can help, but too few calibration samples can be worse than none [2] |

Studies [1] and [2] calibrated neural networks that read eye images, not landmark signals like ours, so M3 must test whether the same holds here.

### Shared or per-driver classifier

One on-road study found that models trained on each driver, with only 3 seconds of video per zone, beat a shared model trained on 40 other drivers: 65.0% against 44.1% over six zones [3]. The shared model already used a road baseline. That study used head movement only, and tested each driver within the same recording, so it does not show whether a personal model survives a new session.

M3 therefore compares:
1. **Shared, no calibration**
2. **Shared + baseline**
3. **Personal, small:** trained only on the session's calibration clips
4. **Personal, full:** trained on that driver's earlier sessions, with the baseline

This needs at least two drivers. With one driver, 2 and 4 are the same.

### Classifier features

Method B uses features calculated from MediaPipe's output, chosen for what we expect to reveal gaze. Training data will be limited, and raw landmarks give over 1,400 numbers per frame, which makes it easy to memorise a face or seating position instead of learning gaze.

Which features work best is a hypothesis to test, so M3 compares four sets:

| Set | Features |
|---|---|
| **F1. Basic** | Horizontal and vertical iris ratio per eye; head yaw, pitch and roll |
| **F2. Engineered** | F1, plus eye openness, left/right ratio average and difference, head angle × iris ratio, and change from the driver's "looking at road" baseline |
| **F3. Engineered + geometric** | F2, plus method A's gaze angles |
| **F4. Raw landmarks** | MediaPipe landmark coordinates only, as a reference |

Raw iris pixel positions are left out of F1 to F3 because they mostly show where the head is in the image.

## 5. Requirements

### Gaze
- **G1** Extract head pose, horizontal and vertical iris position, and eye openness from each frame.
- **G2** Every method returns a zone or `unknown`, plus a confidence score. A and C also return yaw and pitch.
- **G3** Calibrate a driver from a few seconds of looking at each target.

### Attention timer
- **T1** Sound the alarm after a configurable time off-road. Initial value: 2.0 s.
- **T2** Allow a separate, longer limit for mirrors. Initial value: 3.0 s.
- **T3** Accumulate repeated glances, so a brief look at the road does not fully reset the timer.
- **T4** Treat sustained eye closure as off-road.
- **T5** Handle `unknown` separately from off-road, and signal when monitoring is unavailable.
- **T6** Suppress alarms when the car is stationary, once motion data exists.

### Data
- **D1** Record clips as raw video, so new features can be calculated from old recordings. Label each with zone, driver, session and conditions (glasses, lighting, camera position).
- **D2** Replay clips through any method and get the same results each time.
- **D3** Keep recordings, calibration files and model weights out of git.
- **D4** Record people only with their consent, and process everything locally.

## 6. Evaluation

| Test | Methods | Measure |
|---|---|---|
| Dots at known screen positions | A, C | Angular error in degrees |
| Labelled zones | A, B, C | Per-zone precision and recall, confusion matrix |
| Replayed sequences | A, B, C + timer | Missed alarms, false alarms per hour, alarm delay |
| Feature sets F1 to F4 | B | Same measures as labelled zones, on validation sessions |
| Absolute values, changes from baseline, or both | B | Same measures, on validation sessions |
| Shared and per-driver models | B | Same measures, on known drivers' new sessions and on a driver left out of training |
| Feature groups removed one at a time | B | Change in those measures, showing which groups matter |
| Speed | A, B, C | Frames per second and latency |

**Rules**
- Split data by session, never by frame. Neighbouring frames are nearly identical and would inflate results.
- Give every method the same calibration clips.
- Compare feature sets with the same classifiers and session splits: logistic regression first, then a nonlinear model.
- Choose thresholds, features and models on validation sessions. Use the test sessions only for the final comparison.
- Report hard cases separately: eyes moving with the head still, glasses, low light, strong sun.
- Report the share of `unknown` frames alongside accuracy.

**Provisional targets**, to be revised once baseline A is measured:
- Road vs off-road recall of at least 90% for each class on unseen sessions
- At least 15 frames per second on the target device
- Alarm within 0.5 s of the configured limit

## 7. Milestones

| | Deliverable | Done when |
|---|---|---|
| **M1** | Live signals and clip recorder | Signals respond clearly to head and eye movement; clips record and replay |
| **M2** | Method A: geometric | Angular error and zone results reported on a held-out session |
| **M3** | Method B: classifier and feature comparison | Best feature set chosen on validation sessions, then compared with A on the same test sessions |
| **M4** | Method C: pretrained gaze network | Compared with A and B, before and after calibration |
| **M5** | Fine-tuned network (optional) | Compared with calibration alone |
| **M6** | Attention timer and alarm | Replayed sequences meet the alarm targets |
| **M7** | In-car evaluation, parked | Failure conditions known across drivers and lighting |
| **M8** | Raspberry Pi, motion signal, buzzer | Runs in real time and passes parked tests |

Any on-road trial comes after M8, with someone other than the driver operating and watching the system.

## 8. Risks

| Risk | Response |
|---|---|
| Small eye movements with a still head are missed | Test in M2 and report separately |
| The classifier memorises drivers or seating positions | Prefer a small feature set; always test on unseen sessions |
| Glasses glare or sunglasses hide the eyes | Return `unknown`; try camera position and infrared |
| Normal cameras fail at night | Evaluate an infrared camera and light in M7 |
| Moving the camera or seat breaks calibration | Measure the effect; add quick recalibration |
| The gaze network is too slow for a Pi | Measure speed early; A or B may be the deployed method |
| False alarms distract the driver | Track false alarms per hour as a main measure |

## 9. Open questions

- Which Raspberry Pi, camera and budget?
- Do any drivers wear glasses?
- Is night driving required in the first device version?
- Should motion come from GPS or read-only OBD-II?

## 10. References

1. Chen and Shi, [Offset Calibration for Appearance-Based Gaze Estimation via Gaze Decomposition](https://arxiv.org/abs/1905.04451)
2. Liu et al., [A Differential Approach for Gaze Estimation](https://arxiv.org/abs/1904.09459)
3. Fridman et al., [Driver Gaze Region Estimation Without Using Eye Movement](https://arxiv.org/abs/1507.04760)
4. Fridman et al., ["Owl" and "Lizard": Patterns of Head Pose and Eye Pose in Driver Gaze Classification](https://arxiv.org/abs/1508.04028)
5. [Dual-Cameras-Based Driver's Eye Gaze Tracking System with Non-Linear Gaze Point Refinement](https://pmc.ncbi.nlm.nih.gov/articles/PMC8949346/), including its review of earlier calibration methods
6. Ersoy et al., [Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification](https://arxiv.org/abs/2604.22479) (preprint)
