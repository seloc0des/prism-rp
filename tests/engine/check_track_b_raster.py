#!/usr/bin/env python3
"""Checks Track B's visibility raster against Forward+ drawing the same scene (run_track_b_raster.sh).

- Coverage: each pixel of the visibility buffer names the instance Forward+'s screenshot shows there. They may differ
  only on an edge between two instances or the background, where the two rasterize the same triangle a hair apart.
- Depth: where they agree, Track B's depth matches the depth Forward+ writes for the same surfaces.
- Occlusion: the sphere behind the wall gets no meshlet drawn in either phase; the first phase queues its meshlets
  for the second, which drops them.
- Debug views: the instance view paints each instance one colour of its own; the meshlet view splits the sphere.

- Orthographic: the coverage matches Forward+'s there too.
- Reveal: once the wall goes, the second phase draws the sphere the first phase queued against the old depth.

Every dump dir that names materials also holds its run's expected.json from track_b_raster.gd: RIDs differ between
runs. Run with --help for the arguments. Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

EMPTY = 0xFFFFFFFF
NONE = -1
# How far a screenshot pixel may be from an instance's colour, per channel.
COLOR_TOLERANCE = 24
# Edge pixels the two rasterizers may disagree on, as a share of the covered pixels.
MAX_EDGE_SHARE = 0.03


def load_rgba(path: Path, width: int, height: int) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype=np.uint8)[: width * height * 4].reshape(height, width, 4)[..., :3].astype(int)


def screenshot_labels(image: np.ndarray, colors: list[list[int]]) -> np.ndarray:
    labels = np.full(image.shape[:2], NONE)
    for index, color in enumerate(colors):
        near = np.all(np.abs(image - np.array(color)) <= COLOR_TOLERANCE, axis=-1)
        labels[near] = index
    return labels


def vis_labels(dump: Path, width: int, height: int, material_labels: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel, the label of the instance in the visibility buffer and its meshlet, NONE where it's empty."""
    vis = np.frombuffer((dump / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    scene = json.loads((dump / "scene.json").read_text())
    by_instance = np.array([material_labels.get(entry["material"], NONE) for entry in scene["instances"]] + [NONE])
    instance = vis[..., 0].astype(np.int64)
    instance = np.where(vis[..., 0] == EMPTY, len(by_instance) - 1, np.minimum(instance, len(by_instance) - 1))
    return by_instance[instance], np.where(vis[..., 0] == EMPTY, NONE, vis[..., 1] >> 8)


def on_edge(labels: np.ndarray) -> np.ndarray:
    padded = np.pad(labels, 1, mode="edge")
    edge = np.zeros(labels.shape, dtype=bool)
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        edge |= padded[dy:dy + labels.shape[0], dx:dx + labels.shape[1]] != labels
    return edge


def check_coverage(off: np.ndarray, vis: np.ndarray, labels: list[str], visible: list[bool], failures: list[str]) -> None:
    covered = np.count_nonzero((off != NONE) | (vis != NONE))
    differ = off != vis
    inner = differ & ~on_edge(off)
    if np.any(inner):
        y, x = np.argwhere(inner)[0]
        name = lambda i: labels[i] if i != NONE else "nothing"  # noqa: E731
        failures.append(f"{np.count_nonzero(inner)} pixels away from any edge differ, first at ({x}, {y}): "
                        f"Forward+ shows {name(off[y, x])}, the visibility buffer {name(vis[y, x])}")
    if covered == 0 or np.count_nonzero(differ) > MAX_EDGE_SHARE * covered:
        failures.append(f"{np.count_nonzero(differ)} of {covered} covered pixels differ")
    for index, label in enumerate(labels):
        seen_off, seen_vis = np.count_nonzero(off == index), np.count_nonzero(vis == index)
        if visible[index] and (seen_off == 0 or seen_vis == 0):
            failures.append(f"{label}: Forward+ shows {seen_off} pixels of it, the visibility buffer {seen_vis}")


def load_depth(dump: Path, width: int, height: int) -> np.ndarray:
    return np.frombuffer((dump / "depth.bin").read_bytes(), dtype="<f4")[: width * height].reshape(height, width)


def check_depth(track_b: np.ndarray, forward: np.ndarray, agree: np.ndarray, failures: list[str]) -> None:
    error = np.abs(track_b - forward)
    bad = agree & (error > 1e-6 + 1e-4 * np.abs(forward))
    if np.any(bad):
        y, x = np.argwhere(bad)[0]
        failures.append(f"{np.count_nonzero(bad)} pixels' depth differs from Forward+'s, first at ({x}, {y}): "
                        f"{track_b[y, x]} against {forward[y, x]}")
    if not np.any(agree & (forward > 0.0)):
        failures.append("no covered pixel to compare depth on")


def visible_instances(dump: Path, phase: int, candidates: int) -> tuple[tuple[int, ...], set[int]]:
    counters = struct.unpack("<4I", (dump / f"phase{phase}_counters.bin").read_bytes()[:16])
    lists = np.frombuffer((dump / f"phase{phase}_visible.bin").read_bytes(), dtype="<u4").reshape(-1, 2)
    opaque, masked = lists[: counters[0], 0], lists[candidates: candidates + counters[2], 0]
    return counters, set(opaque.tolist()) | set(masked.tolist())


def check_occlusion(dump: Path, labels: list[str], material_labels: dict[str, int], failures: list[str]) -> None:
    scene = json.loads((dump / "scene.json").read_text())
    candidates = json.loads((dump / "raster.json").read_text())["candidates"]
    hidden = [i for i, entry in enumerate(scene["instances"]) if material_labels.get(entry["material"]) == labels.index("hidden_sphere")]
    if len(hidden) != 1:
        failures.append(f"Track B took {len(hidden)} hidden spheres, expected 1")
        return
    phase1, drawn1 = visible_instances(dump, 1, candidates)
    phase2, drawn2 = visible_instances(dump, 2, candidates)
    if hidden[0] in drawn1 or hidden[0] in drawn2:
        failures.append(f"the hidden sphere had meshlets drawn (phase 1: {hidden[0] in drawn1}, phase 2: {hidden[0] in drawn2})")
    if phase1[1] == 0:
        failures.append("phase 1 queued no meshlet for phase 2, so the Hi-Z test hid nothing")
    if phase2[0] + phase2[2] != 0:
        failures.append(f"phase 2 drew {phase2[0] + phase2[2]} meshlets of what phase 1 queued, expected none")


def check_debug_views(instances: np.ndarray, vis: np.ndarray, meshlets: np.ndarray, meshlet_vis: np.ndarray,
                      meshlet_ids: np.ndarray, labels: list[str], failures: list[str]) -> None:
    modal = {}
    for index, label in enumerate(labels):
        pixels = instances[vis == index]
        if len(pixels) == 0:
            continue
        colors, counts = np.unique(pixels, axis=0, return_counts=True)
        modal[label] = tuple(colors[np.argmax(counts)])
        if counts.max() < 0.95 * len(pixels):
            failures.append(f"the instance view paints {label} in {len(colors)} colours")
    if len(set(modal.values())) != len(modal):
        failures.append(f"the instance view gives two instances one colour: {modal}")

    sphere = meshlet_vis == labels.index("sphere")
    meshlets_seen = len(np.unique(meshlet_ids[sphere]))
    colors_seen = len(np.unique(meshlets[sphere], axis=0))
    if meshlets_seen < 2 or colors_seen < meshlets_seen // 2:
        failures.append(f"the meshlet view paints the sphere's {meshlets_seen} meshlets in {colors_seen} colours")


def material_labels(dump: Path) -> dict[str, int]:
    expected = json.loads((dump / "expected.json").read_text())
    return {entry["material"]: i for i, entry in enumerate(expected["instances"])}


def check_reveal(dump: Path, width: int, height: int, labels: list[str], failures: list[str]) -> None:
    """Some frame's first phase queued meshlets that its second phase then drew, and the sphere ended up on screen."""
    lines = [line.split() for line in (dump / "counters.log").read_text().splitlines()]
    frames = [(int(a[2]), int(b[1]) + int(b[3])) for a, b in zip(lines, lines[1:]) if a[0] == "phase1" and b[0] == "phase2"]
    if not any(queued > 0 and drawn > 0 for queued, drawn in frames):
        failures.append(f"revealed, no frame's second phase drew what its first queued: {frames}")
    vis, _ = vis_labels(dump, width, height, material_labels(dump))
    if not np.any(vis == labels.index("hidden_sphere")):
        failures.append("revealed, the sphere behind the wall isn't in the visibility buffer")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--off", type=Path, required=True, help="screenshot with Track B off")
    parser.add_argument("--force", type=Path, required=True, help="dump dir of the forced run with the instance view")
    parser.add_argument("--instances", type=Path, required=True, help="that run's screenshot")
    parser.add_argument("--own-nothing", type=Path, required=True, help="dump dir of the run that owns nothing")
    parser.add_argument("--meshlets", type=Path, required=True, help="dump dir of the meshlet-view run")
    parser.add_argument("--meshlet-view", type=Path, required=True, help="that run's screenshot")
    parser.add_argument("--off-ortho", type=Path, required=True, help="screenshot with an orthographic camera, Track B off")
    parser.add_argument("--ortho", type=Path, required=True, help="dump dir of the forced orthographic run")
    parser.add_argument("--reveal", type=Path, required=True, help="dump dir of the forced run that hides the wall")
    args = parser.parse_args()

    expected = json.loads((args.force / "expected.json").read_text())
    width, height = expected["width"], expected["height"]
    labels = [entry["label"] for entry in expected["instances"]]
    colors = [entry["color"] for entry in expected["instances"]]
    visible = [entry["visible"] for entry in expected["instances"]]

    failures: list[str] = []
    off = screenshot_labels(load_rgba(args.off, width, height), colors)
    vis, _ = vis_labels(args.force, width, height, material_labels(args.force))
    check_coverage(off, vis, labels, visible, failures)
    check_depth(load_depth(args.force, width, height), load_depth(args.own_nothing, width, height), (off == vis) & (vis != NONE), failures)
    check_occlusion(args.force, labels, material_labels(args.force), failures)
    meshlet_vis, meshlet_ids = vis_labels(args.meshlets, width, height, material_labels(args.meshlets))
    check_debug_views(load_rgba(args.instances, width, height), vis, load_rgba(args.meshlet_view, width, height),
                      meshlet_vis, meshlet_ids, labels, failures)

    ortho_failures: list[str] = []
    ortho_vis, _ = vis_labels(args.ortho, width, height, material_labels(args.ortho))
    check_coverage(screenshot_labels(load_rgba(args.off_ortho, width, height), colors), ortho_vis, labels, visible, ortho_failures)
    failures += [f"orthographic: {failure}" for failure in ortho_failures]
    check_reveal(args.reveal, width, height, labels, failures)

    for failure in failures:
        print(f"FAIL: {failure}")
    print("PASS" if not failures else "FAIL")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
