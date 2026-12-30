# Driver Attention Monitor

An experimental in-car system that estimates where a driver is looking and sounds an alarm when they look away from the road for too long.

It is a learning project comparing three approaches to gaze estimation: geometric formulas, a classifier on facial landmarks, and a pretrained gaze network.

**This is not a validated safety device.**

See the [PRD](docs/PRD.md) for scope, evaluation and milestones, and the [research summary](driver_attentiveness_cold_start_summary.md) for background.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check
```

Recordings (`data/`) and model weights (`models/`) are kept out of git.

## Status

Project setup is complete. Next is M1: live signals and the clip recorder.
