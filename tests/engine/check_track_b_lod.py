#!/usr/bin/env python3
"""Checks Track B's cluster LOD cut in run_track_b_lod.sh's scene: a bumpy terrain running into the distance and a
sphere.

- Crack-free: every pixel full detail covers, away from its silhouettes by more than the threshold, the LOD cut covers
  too, so a crack can't hide by reaching a silhouette; and no empty pixel lies inside a surface, unconnected to the
  image's border (8-connected) as background is.
- The cut mixes levels within the terrain: with LOD on, it draws full-detail and coarser meshlets of that one surface;
  with it off, every surface draws only full detail.
- Nothing goes missing: the pixels the LOD cut covers match full detail's but for a thin band along silhouettes.
- The culler's LOD scale is the one the camera and the threshold give.
- The LOD debug view paints every full-detail meshlet one colour, and coarser meshlets others.

Run with --help for the arguments. Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

EMPTY = 0xFFFFFFFF
# Covered pixels the LOD cut may gain or lose against full detail, as a share of full detail's: the silhouettes move
# by at most the threshold's few pixels.
MAX_COVERAGE_CHANGE = 0.02
# How far inside full detail's silhouettes every pixel has to stay covered: run_track_b_lod.sh's threshold, 3 pixels,
# and one more.
SILHOUETTE_MARGIN = 4
# run_track_b_lod.sh's view: track_b_lod.gd's 60-degree camera (Godot keeps the height), 320 pixels wide at scale 1,
# and a 3-pixel threshold. lod_scale = 0.5 * P11 * internal height / (threshold / width * width).
EXPECTED_LOD_SCALE = 0.5 / np.tan(np.radians(30.0)) * 180 / 3.0


def coverage(dump: Path) -> np.ndarray:
    raster = json.loads((dump / "raster.json").read_text())
    width, height = raster["width"], raster["height"]
    vis = np.frombuffer((dump / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    return vis[..., 0] != EMPTY


def enclosed_empty_pixels(covered: np.ndarray) -> int:
    """Empty pixels that no path of empty pixels joins to the border."""
    empty = ~covered
    reached = np.zeros_like(empty)
    reached[0, :], reached[-1, :], reached[:, 0], reached[:, -1] = empty[0, :], empty[-1, :], empty[:, 0], empty[:, -1]
    while True:
        padded = np.pad(reached, 1)
        grown = reached.copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                grown |= padded[dy:dy + reached.shape[0], dx:dx + reached.shape[1]]
        grown &= empty
        if np.array_equal(grown, reached):
            return int(np.count_nonzero(empty & ~reached))
        reached = grown


def eroded(covered: np.ndarray, margin: int) -> np.ndarray:
    """Covered pixels at least `margin` pixels (8-connected steps) from any uncovered one or the image's border."""
    inside = covered.copy()
    for _ in range(margin):
        padded = np.pad(inside, 1, constant_values=False)
        shrunk = inside.copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                shrunk &= padded[dy:dy + inside.shape[0], dx:dx + inside.shape[1]]
        inside = shrunk
    return inside


def drawn_levels(dump: Path, only: str | None = None) -> tuple[int, int]:
    """Meshlets drawn in both phases at full detail and at coarser levels, of every mesh or the one named `only`. The
    dump's meshes.json, from track_b_lod.gd's --meshes, names its run's mesh RIDs."""
    meshes = json.loads((dump / "meshes.json").read_text())
    scene = json.loads((dump / "scene.json").read_text())
    candidates = json.loads((dump / "raster.json").read_text())["candidates"]
    lod0 = [meshes[entry["mesh"]]["lod0"] for entry in scene["instances"]]
    counted = [only is None or meshes[entry["mesh"]]["name"] == only for entry in scene["instances"]]
    full = coarse = 0
    for phase in (1, 2):
        counters = struct.unpack("<4I", (dump / f"phase{phase}_counters.bin").read_bytes()[:16])
        lists = np.frombuffer((dump / f"phase{phase}_visible.bin").read_bytes(), dtype="<u4").reshape(-1, 2)
        for instance, meshlet in np.concatenate([lists[: counters[0]], lists[candidates: candidates + counters[2]]]):
            if not counted[instance]:
                continue
            if meshlet < lod0[instance]:
                full += 1
            else:
                coarse += 1
    return full, coarse


def check_lod_view(view: Path, shot: Path, failures: list[str]) -> None:
    """Per mesh: its full-detail pixels share one colour, and its coarser pixels avoid it. The scene is unshaded and
    without anti-aliasing, so the colours are exact."""
    meshes = json.loads((view / "meshes.json").read_text())
    raster = json.loads((view / "raster.json").read_text())
    width, height = raster["width"], raster["height"]
    shot_bytes = shot.read_bytes()
    if len(shot_bytes) != width * height * 4:
        failures.append(f"the LOD view's screenshot is {len(shot_bytes)} bytes, the {width}x{height} view needs {width * height * 4}")
        return
    vis = np.frombuffer((view / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    image = np.frombuffer(shot_bytes, dtype=np.uint8).reshape(height, width, 4)[..., :3]
    scene = json.loads((view / "scene.json").read_text())
    entries = [meshes[entry["mesh"]] for entry in scene["instances"]]
    covered = vis[..., 0] != EMPTY
    instance = np.where(covered, np.minimum(vis[..., 0], len(entries) - 1), 0)
    lod0 = np.array([entry["lod0"] for entry in entries])
    full = covered & ((vis[..., 1] >> 8) < lod0[instance])
    if not full.any() or not (covered & ~full).any():
        failures.append(f"the LOD view has {full.sum()} full-detail and {(covered & ~full).sum()} coarser pixels")
        return
    # Full detail has one colour across the scene, and no mesh's coarser pixels may take it.
    colors, counts = np.unique(image[full], axis=0, return_counts=True)
    full_color = colors[np.argmax(counts)]
    for name in sorted({entry["name"] for entry in entries}):
        mine = covered & np.isin(instance, [i for i, entry in enumerate(entries) if entry["name"] == name])
        mine_full, mine_coarse = mine & full, mine & ~full
        shared = np.all(image[mine_full] == full_color, axis=-1).mean() if mine_full.any() else 1.0
        taken = np.all(image[mine_coarse] == full_color, axis=-1).mean() if mine_coarse.any() else 0.0
        print(f"LOD view: {name}: {shared:.1%} of {mine_full.sum()} full-detail pixels and {taken:.1%} of "
              f"{mine_coarse.sum()} coarser pixels are {full_color.tolist()}")
        if shared < 0.999:
            failures.append(f"the LOD view paints {1 - shared:.1%} of {name}'s full-detail pixels another colour")
        if taken > 0.001:
            failures.append(f"the LOD view paints {taken:.1%} of {name}'s coarser pixels full detail's colour")


def check(lod: Path, off: Path, view: Path, view_shot: Path) -> list[str]:
    failures = []
    for name, dump in (("LOD", lod), ("full detail", off)):
        holes = enclosed_empty_pixels(coverage(dump))
        if holes:
            failures.append(f"{name}: {holes} empty pixels inside surfaces")
    full, coarse = drawn_levels(lod)
    print(f"LOD: drew {full} full-detail and {coarse} coarser meshlets")
    terrain_full, terrain_coarse = drawn_levels(lod, "Terrain")
    print(f"LOD: the terrain drew {terrain_full} full-detail and {terrain_coarse} coarser meshlets")
    if terrain_full == 0 or terrain_coarse == 0:
        failures.append(f"the LOD cut doesn't mix levels within the terrain ({terrain_full} full detail, {terrain_coarse} coarser)")
    off_full, off_coarse = drawn_levels(off)
    print(f"full detail: drew {off_full} full-detail and {off_coarse} coarser meshlets")
    if off_coarse:
        failures.append(f"with LOD off, {off_coarse} coarser meshlets were drawn")
    if full + coarse >= off_full:
        failures.append(f"the LOD cut drew {full + coarse} meshlets, full detail {off_full}")
    lod_covered, off_covered = coverage(lod), coverage(off)
    missing = np.count_nonzero(eroded(off_covered, SILHOUETTE_MARGIN) & ~lod_covered)
    print(f"LOD: {missing} pixels inside full detail's silhouettes are empty")
    if missing:
        failures.append(f"the LOD cut leaves {missing} pixels empty inside full detail's silhouettes")
    raster = json.loads((lod / "raster.json").read_text())
    print(f"LOD: lod_mode {raster['lod_mode']}, lod_scale {raster['lod_scale']:.3f} (expected 1, {EXPECTED_LOD_SCALE:.3f})")
    if raster["lod_mode"] != 1 or abs(raster["lod_scale"] - EXPECTED_LOD_SCALE) > 1e-3 * EXPECTED_LOD_SCALE:
        failures.append(f"the culler's LOD mode and scale are {raster['lod_mode']} and {raster['lod_scale']}")
    if json.loads((off / "raster.json").read_text())["lod_mode"] != 0:
        failures.append("with --prism-trackb-lod=off the culler's LOD mode isn't off")
    check_lod_view(view, view_shot, failures)
    changed = np.count_nonzero(lod_covered != off_covered) / max(np.count_nonzero(off_covered), 1)
    print(f"coverage changed on {changed:.2%} of full detail's pixels")
    if changed > MAX_COVERAGE_CHANGE:
        failures.append(f"the LOD cut's coverage differs from full detail's on {changed:.2%} of its pixels")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lod", type=Path, required=True, help="the dump with LOD on, holding its meshes.json")
    parser.add_argument("--off", type=Path, required=True, help="the dump with --prism-trackb-lod=off, likewise")
    parser.add_argument("--view", type=Path, required=True, help="the dump with --prism-trackb-view=lod, likewise")
    parser.add_argument("--view-shot", type=Path, required=True, help="that run's --screenshot")
    args = parser.parse_args()
    failures = check(args.lod, args.off, args.view, args.view_shot)
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
