#!/usr/bin/env python3
"""Checks that Track B's casters shadow Forward+'s receivers as Forward+'s own casters do (run_track_b_shadows.sh).

All three dumps are of one light in track_b_shadows.gd's scene, ending on the same frame:

- --forward: Track B owns nothing, so Forward+ draws the casters too.
- --force: Track B owns the two casters, the sphere and the alpha-scissor plane.
- --unshadowed: as --force, with the light's shadows off.

The checks, on the colour Forward+ wrote before the sky and transparents:

- Track B owns exactly the two casters.
- Every receiver pixel is identical between --forward and --force. Receivers are the pixels Track B didn't draw,
  less a one-pixel border round its coverage, where the two rasterize a caster's edge a hair apart.
- The shadows are there: in each half of the frame, the sphere's on the left and the alpha-scissor plane's on the right,
  enough receiver pixels are clearly darker in --force than in --unshadowed, and none brighter.

Run with --help for the arguments. Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EMPTY = 0xFFFFFFFF
CASTERS = 2
# A receiver pixel in shadow keeps at most this share of its unshadowed light.
SHADOWED_SHARE = 0.6
# Receiver pixels in each caster's shadow, at 320 x 180. Measured on lavapipe: 271 and 306 for the sun, 3,230 and 707
# for the omni, 1,888 and 896 for the spot (the sphere's first).
MIN_SHADOWED_PIXELS = 100
# Receivers have to cover at least this share of the frame, or the scene lost its floor and wall.
MIN_RECEIVER_SHARE = 0.5


def color_frame(dump: Path) -> int | None:
    for line in (dump / "readbacks.log").read_text().splitlines():
        name, frame = line.split()
        if name == "color":
            return int(frame)
    return None


def load_color(dump: Path, width: int, height: int) -> np.ndarray:
    return np.frombuffer((dump / "color.bin").read_bytes(), dtype="<f4")[: width * height * 4].reshape(height, width, 4)


def receivers(covered: np.ndarray) -> np.ndarray:
    padded = np.pad(covered, 1)
    near = np.zeros(covered.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            near |= padded[dy:dy + covered.shape[0], dx:dx + covered.shape[1]]
    return ~near


def luminance(color: np.ndarray) -> np.ndarray:
    return color[..., :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def check(forward: Path, force: Path, unshadowed: Path, failures: list[str]) -> None:
    frames = {dump.name: color_frame(dump) for dump in (forward, force, unshadowed)}
    if None in frames.values() or len(set(frames.values())) != 1:
        failures.append(f"the colour dumps come from different frames: {frames}")
        return

    owned = len(json.loads((force / "scene.json").read_text())["instances"])
    if owned != CASTERS:
        failures.append(f"Track B owns {owned} surfaces, not the {CASTERS} casters")

    raster = json.loads((force / "raster.json").read_text())
    width, height = raster["width"], raster["height"]
    vis = np.frombuffer((force / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    mask = receivers(vis[..., 0] != EMPTY)
    if mask.mean() < MIN_RECEIVER_SHARE:
        failures.append(f"receivers cover {mask.mean():.0%} of the frame, under {MIN_RECEIVER_SHARE:.0%}")

    with_track_b = load_color(force, width, height)
    differ = np.any(load_color(forward, width, height) != with_track_b, axis=-1) & mask
    if np.any(differ):
        y, x = np.argwhere(differ)[0]
        failures.append(f"{np.count_nonzero(differ)} of {np.count_nonzero(mask)} receiver pixels differ from Forward+'s, "
                        f"first at ({x}, {y})")

    lit, unlit = luminance(with_track_b), luminance(load_color(unshadowed, width, height))
    shadowed = (lit < SHADOWED_SHARE * unlit) & mask
    brighter = np.count_nonzero((lit > unlit * 1.0001 + 1e-6) & mask)
    halves = {"sphere's": shadowed[:, : width // 2], "plane's": shadowed[:, width // 2:]}
    counts = {caster: np.count_nonzero(half) for caster, half in halves.items()}
    print(f"receiver pixels in shadow: {counts}; {brighter} brighter with shadows on")
    for caster, count in counts.items():
        if count < MIN_SHADOWED_PIXELS:
            failures.append(f"only {count} receiver pixels are in the {caster} shadow, under {MIN_SHADOWED_PIXELS}")
    if brighter:
        failures.append(f"{brighter} receiver pixels are brighter with shadows on")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forward", type=Path, required=True, help="the dump with Track B owning nothing")
    parser.add_argument("--force", type=Path, required=True, help="the dump with Track B owning the casters")
    parser.add_argument("--unshadowed", type=Path, required=True, help="as --force, with the light's shadows off")
    args = parser.parse_args()

    failures: list[str] = []
    check(args.forward, args.force, args.unshadowed, failures)
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
