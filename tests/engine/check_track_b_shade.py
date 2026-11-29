#!/usr/bin/env python3
"""Checks Track B's normal_roughness and velocity against Forward+'s for the same scene (run_track_b_shade.sh).

The --forward dump comes from a run with Track B owning nothing, so Forward+ draws everything; the --force dump from a
run with Track B drawing what it owns. Both end on the same frame.

- normal_roughness: on every pixel Track B drew, the decoded normal is within a degree or so of Forward+'s and the
  roughness byte within a step, including Forward+'s mirrored encoding for an instance that moved. Everywhere else
  the two are identical.
- Velocity: on every pixel Track B drew, within a hundredth of a pixel of Forward+'s; identical everywhere else.
- Counts: the classify, resolve and shade passes each cover every pixel of the visibility buffer exactly once.
- Colour: finite, and lit, on every pixel Track B drew.

Run with --help for the arguments. Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

EMPTY = 0xFFFFFFFF
# The pass counters in vis_shading_common.glsl: covered, resolved, shaded.
COUNTER_NAMES = ("covered by the classify pass", "resolved", "shaded")
# Measured on lavapipe: 0.03 degrees at the 99th percentile, 3.7 on the worst pixel, a silhouette. The two sample the
# normal map with slightly different gradients, and interpolate the vertex normals each their own way.
MAX_ANGLE_P99 = 1.5
MAX_ANGLE = 10.0
# Roughness bytes: a step apart at most on all but a few silhouette pixels, where a texture's mip choice differs.
MAX_ROUGHNESS_STEP_SHARE = 0.01
MAX_ROUGHNESS_STEPS = 4
# In pixels. Measured: 0.0007.
MAX_VELOCITY_ERROR = 0.01
# The scene's camera moves this much on screen per frame, about a pixel; less means the dump caught a still frame.
MIN_MEAN_VELOCITY = 0.1


def last_frames(dump: Path) -> dict[str, int]:
    frames = {}
    for line in (dump / "readbacks.log").read_text().splitlines():
        name, frame = line.split()
        frames[name] = int(frame)
    return frames


def rgba32f(dump: Path, name: str, width: int, height: int) -> np.ndarray:
    return np.frombuffer((dump / f"{name}.bin").read_bytes(), dtype="<f4")[: width * height * 4].reshape(height, width, 4)


def decode_normals(normal_roughness: np.ndarray) -> np.ndarray:
    v = normal_roughness[..., :3] * 2.0 - 1.0
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def check_frames(forward: Path, force: Path, failures: list[str]) -> None:
    forward_frames, force_frames = last_frames(forward), last_frames(force)
    names = ("vis", "depth", "color", "normal_roughness", "velocity", "shade_counters")
    if len({force_frames.get(name) for name in names}) != 1:
        failures.append(f"the Track B dump's files come from different frames: {force_frames}")
    for name in ("normal_roughness", "velocity"):
        if forward_frames.get(name) != force_frames.get(name):
            failures.append(f"{name} comes from frame {forward_frames.get(name)} with Track B owning nothing, "
                            f"{force_frames.get(name)} with it on")


def check_normal_roughness(forward: np.ndarray, force: np.ndarray, covered: np.ndarray, failures: list[str]) -> None:
    angle = np.degrees(np.arccos(np.clip(np.sum(decode_normals(forward) * decode_normals(force), axis=-1), -1.0, 1.0)))[covered]
    if np.percentile(angle, 99) > MAX_ANGLE_P99 or angle.max() > MAX_ANGLE:
        failures.append(f"normals differ by {np.percentile(angle, 99):.2f} degrees at the 99th percentile and "
                        f"{angle.max():.2f} at worst (limits {MAX_ANGLE_P99} and {MAX_ANGLE})")
    steps = np.rint(np.abs(forward[..., 3] - force[..., 3]) * 255.0)[covered]
    if np.mean(steps > 1) > MAX_ROUGHNESS_STEP_SHARE or steps.max() > MAX_ROUGHNESS_STEPS:
        failures.append(f"roughness differs by more than a step on {np.count_nonzero(steps > 1)} of {steps.size} pixels, "
                        f"by {int(steps.max())} steps at worst")
    # Forward+ mirrors the roughness of an instance that moved this frame above 0.5. The scene has both kinds.
    dynamic = np.mean(forward[..., 3][covered] > 0.5)
    if not 0.0 < dynamic < 1.0:
        failures.append(f"{dynamic:.0%} of Track B's pixels are from instances that moved: the scene should have both kinds")
    outside = ~covered
    if not np.array_equal(forward[outside], force[outside]):
        failures.append(f"normal_roughness differs on {np.count_nonzero(np.any(forward != force, axis=-1) & outside)} "
                        "pixels Track B didn't draw")


def check_velocity(forward: np.ndarray, force: np.ndarray, covered: np.ndarray, failures: list[str]) -> None:
    size = np.array([forward.shape[1], forward.shape[0]])
    error = np.linalg.norm((force - forward) * size, axis=-1)[covered]
    if error.max() > MAX_VELOCITY_ERROR:
        failures.append(f"velocity differs by up to {error.max():.4f} pixels (limit {MAX_VELOCITY_ERROR})")
    motion = np.linalg.norm(forward * size, axis=-1)[covered].mean()
    if motion < MIN_MEAN_VELOCITY:
        failures.append(f"Forward+'s velocity averages {motion:.3f} pixels on Track B's pixels: the dump caught a still frame")
    outside = ~covered
    if not np.array_equal(forward[outside], force[outside]):
        failures.append(f"velocity differs on {np.count_nonzero(np.any(forward != force, axis=-1) & outside)} pixels "
                        "Track B didn't draw")


def check_counters(force: Path, covered: np.ndarray, failures: list[str]) -> None:
    counters = struct.unpack("<3I", (force / "shade_counters.bin").read_bytes()[:12])
    expected = int(np.count_nonzero(covered))
    for name, count in zip(COUNTER_NAMES, counters):
        if count != expected:
            failures.append(f"{count} pixels were {name}, not the {expected} the visibility buffer holds")


def check_color(color: np.ndarray, instance: np.ndarray, covered: np.ndarray, failures: list[str]) -> None:
    if not np.all(np.isfinite(color[covered])):
        failures.append("Track B wrote a colour that isn't finite")
    for index in np.unique(instance[covered]):
        mean = color[covered & (instance == index)][:, :3].mean()
        if mean < 0.01:
            failures.append(f"instance {index}'s pixels are black (mean {mean:.4f})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forward", type=Path, required=True, help="the dump with Track B owning nothing")
    parser.add_argument("--force", type=Path, required=True, help="the dump with Track B forced on")
    args = parser.parse_args()

    raster = json.loads((args.force / "raster.json").read_text())
    width, height = raster["width"], raster["height"]
    vis = np.frombuffer((args.force / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    covered = vis[..., 0] != EMPTY

    failures: list[str] = []
    if not np.any(covered):
        failures.append("Track B drew nothing")
    else:
        check_frames(args.forward, args.force, failures)
        check_normal_roughness(rgba32f(args.forward, "normal_roughness", width, height),
                               rgba32f(args.force, "normal_roughness", width, height), covered, failures)
        check_velocity(rgba32f(args.forward, "velocity", width, height)[..., :2],
                       rgba32f(args.force, "velocity", width, height)[..., :2], covered, failures)
        check_counters(args.force, covered, failures)
        check_color(rgba32f(args.force, "color", width, height), vis[..., 0], covered, failures)

    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
