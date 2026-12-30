# PRD: Driver Attention Monitor

Status: draft v0.1, 2026-12-30

## 1. Purpose

Build an in-car camera system that estimates where the driver is looking and sounds an alarm when they look away from the road for too long while the car is moving.

**The main goal is learning.** The project compares three ways of estimating gaze, on the same data, to understand what each adds. A working device is the second goal.

This is an experimental aid. It is not a validated safety device and must not be relied on as one.

## 2. Users

A small, known group of people who regularly drive one car. This makes a short calibration per driver practical.

## 3. Scope

**In scope**
- Classify gaze into zones: road, mirrors, dashboard, centre console, phone/lap, other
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
| Input | Head pose + iris position | Same signals as A | Face image |
| Output | Gaze angles | Zone | Gaze angles |
| Getting a zone | Calibrated angle thresholds | Direct | Same thresholds as A, or a small classifier |

Methods are built in the order A, B, C. They share one interface, so the timer and evaluation code do not depend on the method used.

## 5. Requirements

### Gaze
- **G1** Extract head pose, iris position and eye openness from each frame.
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
- **D1** Record clips with zone, driver, session and conditions (glasses, lighting, camera position).
- **D2** Replay clips through any method and get the same results each time.
- **D3** Keep recordings, calibration files and model weights out of git.
- **D4** Record people only with their consent, and process everything locally.

## 6. Evaluation

| Test | Methods | Measure |
|---|---|---|
| Dots at known screen positions | A, C | Angular error in degrees |
| Labelled zones | A, B, C | Per-zone precision and recall, confusion matrix |
| Replayed sequences | A, B, C + timer | Missed alarms, false alarms per hour, alarm delay |
| Speed | A, B, C | Frames per second and latency |

**Rules**
- Split data by session, never by frame. Neighbouring frames are nearly identical and would inflate results.
- Give every method the same calibration clips.
- Choose thresholds without looking at the test sessions.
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
| **M3** | Method B: classifier | Compared with A on the same sessions |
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
