#!/usr/bin/env python3
"""Checks that Track B's cluster LOD cut looks like full detail at Gate 3's viewpoint (scene 06), on a real GPU.

It renders the scene with the custom editor binary, fullscreen at 1920x1080 and render scale 1, with Lumina and SDFGI
off (their noise and settling would swamp the comparison) and SSR on (so Forward+ keeps normal_roughness, which
Track B's resolve fills and its dump reads back). The camera holds still at the scene's viewpoint, or dollies forward.

- Raw images (no anti-aliasing): LOD, full detail, and full detail shifted half a pixel, the noise floor of a
  sub-pixel change. LOD's mean FLIP against full detail is no worse than the shift's. Per mesh, LOD's normals differ
  from full detail's no more than the shift's do (99th percentile, on pixels both draw with the same instance). The
  bush band, which stays at full detail, covers within 0.5% of the pixels it covers at full detail.
- Through Chronos TAA, the image players see, after the still camera has converged: FLIP's 99th percentile against
  full detail is under 0.1.
- A dolly through TAA: LOD adds no flicker, i.e. on every pair of frames its frame-to-frame FLIP is within 1% of full
  detail's; and on every frame its mean FLIP against full detail stays under the raw noise floor.

The meshes have detail finer than a pixel at this distance, so absolute limits on the raw images would measure
aliasing: full detail fails them against itself after a half-pixel move.

    VK_INSTANCE_LAYERS="" .venv/bin/python tests/check_lod_quality.py --godot-bin engine/godot/bin/godot.linuxbsd.editor.x86_64.prism

Needs a 1920x1080 display, scene 06's meshes (tools/make_meshlet_stress.py, then an import), and numpy, pillow,
flip-evaluator and OpenEXR. Takes a few minutes and about 600 MB in --out-dir. Exits 0 and prints PASS, or prints each
failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests" / "reference"))

SCENE = "res://benchmarks/06_meshlet_stress.tscn"
RESOLUTION = (1920, 1080)
EMPTY = 0xFFFFFFFF
# The rig flags every run shares; see the docstring for why.
COMMON = ["--prism-trackb=force", "--prism-render-scale=1.0", "--prism-lumina=off", "--prism-sdfgi=off", "--prism-ssr=on"]
RAW = ["--prism-chronos=off", "--prism-dolly=0"]
LOD_OFF = ["--prism-trackb-lod=off"]
SHIFT = 0.5
RAW_FRAME = 60
# Chronos' 8-phase jitter has long converged by then.
TAA_FRAME = 120
DOLLY_SPEED = 0.03  # metres per frame: 1.8 m over the saved frames, enough for many clusters to change level
DOLLY_FRAMES = range(60, 120)
MAX_P99 = 0.1
MAX_FOLIAGE_CHANGE = 0.005
MAX_FLICKER_RATIO = 1.01
FOLIAGE = "Bush"
# What a run writes, cleared first: Track B skips its dump when it draws nothing, which would leave an older run's.
OUTPUTS = ("shot.png", "*.bin", "*.json", "*.log", "frame_*.exr")


def run_godot(godot: str, out: Path, extra: list[str]) -> list[str]:
    """Runs scene 06 with `extra` rig arguments, its log in out/godot.log. Returns its failures."""
    out.mkdir(parents=True, exist_ok=True)
    for pattern in OUTPUTS:
        for stale in out.glob(pattern):
            stale.unlink()
    cmd = [godot, "--rendering-driver", "vulkan", "--audio-driver", "Dummy", "--fullscreen", "--disable-vsync",
           "--fixed-fps", "60", "--path", str(REPO / "project"), SCENE, "--", *COMMON, *extra]
    log = out / "godot.log"
    with log.open("w") as f:
        status = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    text = log.read_text(errors="replace")
    failures = [f"{out.name}: Godot exited with status {status}"] if status else []
    if re.search(r"^(SCRIPT |SHADER )?ERROR: |^SCRIPT ERROR", text, re.MULTILINE):
        failures.append(f"{out.name}: Godot printed an error (see {log})")
    return failures


def still(godot: str, out: Path, frame: int, extra: list[str]) -> list[str]:
    return run_godot(godot, out, [f"--qa-capture-frame={frame}", f"--quit-after={frame + 2}",
                                  f"--qa-screenshot-out={out / 'shot.png'}", *extra])


def render(godot: str, out: Path) -> list[str]:
    failures = []
    for name, extra in (("raw_lod", ["--prism-pixel-offset=0,0"]),
                        ("raw_full", ["--prism-pixel-offset=0,0", *LOD_OFF]),
                        ("raw_shift", [f"--prism-pixel-offset={SHIFT},{SHIFT}", *LOD_OFF])):
        dump = out / name
        failures += still(godot, dump, RAW_FRAME, [*RAW, *extra, f"--prism-trackb-dump={dump}",
                                                   f"--prism-stress-table={dump / 'table.json'}"])
    for name, extra in (("taa_lod", []), ("taa_full", LOD_OFF)):
        failures += still(godot, out / name, TAA_FRAME, ["--prism-dolly=0", *extra])
    frames = ",".join(str(f) for f in DOLLY_FRAMES)
    for name, extra in (("dolly_lod", []), ("dolly_full", LOD_OFF)):
        failures += run_godot(godot, out / name, [f"--prism-dolly={DOLLY_SPEED}", f"--qa-exr-frames={frames}",
                                                  f"--qa-exr-dir={out / name}", f"--quit-after={DOLLY_FRAMES[-1] + 3}",
                                                  *extra])
    return failures


def flip(reference: np.ndarray, test: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean LDR FLIP and the per-pixel error map of two sRGB images in [0, 1]."""
    import flip_evaluator

    errors, mean, _ = flip_evaluator.evaluate(reference, test, "LDR", applyMagma=False)
    return float(mean), np.squeeze(np.asarray(errors, dtype=np.float32))


def load_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def load_exr_srgb(path: Path) -> np.ndarray:
    """A saved frame: the viewport's linear, tonemapped values, encoded to sRGB as the screen shows them."""
    import exr

    x = np.clip(exr.load_rgb(path), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def read_dump(dump: Path) -> dict:
    raster = json.loads((dump / "raster.json").read_text())
    width, height = raster["width"], raster["height"]
    vis = np.frombuffer((dump / "vis.bin").read_bytes(), dtype="<u4")[: width * height * 2].reshape(height, width, 2)
    normal_roughness = np.frombuffer((dump / "normal_roughness.bin").read_bytes(), dtype="<f4")
    instances = json.loads((dump / "scene.json").read_text())["instances"]
    table = json.loads((dump / "table.json").read_text())
    return {
        "raster": raster,
        "instance": vis[..., 0],
        "normals": decode_normals(normal_roughness[: width * height * 4].reshape(height, width, 4)),
        "names": [table[entry["mesh"]]["name"] for entry in instances],
        # An instance's packed transform and flags, the same in every run (its mesh RID isn't).
        "keys": [entry["bytes"] for entry in instances],
        "counters": np.frombuffer((dump / "shade_counters.bin").read_bytes(), dtype="<u4")[:3],
    }


def decode_normals(normal_roughness: np.ndarray) -> np.ndarray:
    v = normal_roughness[..., :3] * 2.0 - 1.0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def mesh_names(instance: np.ndarray, names: list[str]) -> np.ndarray:
    """Each pixel's mesh name, "" where Track B drew nothing."""
    lookup = np.array([*names, ""])
    return lookup[np.where(instance == EMPTY, len(names), np.minimum(instance, len(names) - 1))]


def normal_p99_by_mesh(full: dict, other: dict) -> dict[str, float]:
    """Per mesh, the 99th percentile of the angle (degrees) between the two runs' normals, on pixels both draw with
    the same instance."""
    same = (full["instance"] == other["instance"]) & (full["instance"] != EMPTY)
    cosine = np.clip(np.sum(full["normals"] * other["normals"], axis=-1), -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))
    names = mesh_names(full["instance"], full["names"])
    return {name: float(np.percentile(angles[same & (names == name)], 99))
            for name in sorted(set(full["names"])) if np.any(same & (names == name))}


def coverage_of(dump: dict, mesh: str) -> int:
    return int(np.count_nonzero(mesh_names(dump["instance"], dump["names"]) == mesh))


def check_dumps(dumps: dict[str, dict], failures: list[str]) -> None:
    keys = {name: dump["keys"] for name, dump in dumps.items()}
    if len({tuple(k) for k in keys.values()}) > 1:
        failures.append(f"the runs list Track B's instances differently ({', '.join(f'{n}: {len(k)}' for n, k in keys.items())}),"
                        " so their pixels can't be compared instance by instance")
    for name, dump in dumps.items():
        drawn = dump["instance"][dump["instance"] != EMPTY]
        if drawn.size and int(drawn.max()) >= len(dump["names"]):
            failures.append(f"{name}: pixels name instance {int(drawn.max())}, past the {len(dump['names'])} the dump lists")
        raster = dump["raster"]
        if (raster["width"], raster["height"]) != RESOLUTION:
            failures.append(f"{name}: Track B drew a {raster['width']}x{raster['height']} view, not {RESOLUTION}")
        covered, resolved, shaded = (int(c) for c in dump["counters"])
        if not covered or resolved != covered or shaded != covered:
            failures.append(f"{name}: {covered} pixels covered, {resolved} resolved, {shaded} shaded")
    modes = {name: dump["raster"]["lod_mode"] for name, dump in dumps.items()}
    if modes != {"raw_lod": 1, "raw_full": 0, "raw_shift": 0}:
        failures.append(f"the culler's LOD modes are {modes}")


def check_raw(out: Path, report: dict, failures: list[str]) -> float:
    """The raw stills' checks. Returns the noise floor, the shift's mean FLIP."""
    dumps = {name: read_dump(out / name) for name in ("raw_lod", "raw_full", "raw_shift")}
    check_dumps(dumps, failures)
    full = load_png(out / "raw_full" / "shot.png")
    lod_mean, _ = flip(full, load_png(out / "raw_lod" / "shot.png"))
    floor, _ = flip(full, load_png(out / "raw_shift" / "shot.png"))
    report["raw"] = {"lod_mean_flip": lod_mean, "noise_floor_mean_flip": floor}
    print(f"raw: LOD's mean FLIP {lod_mean:.4f}, the half-pixel shift's {floor:.4f}")
    if lod_mean > floor:
        failures.append(f"raw: LOD's mean FLIP {lod_mean:.4f} is over the half-pixel noise floor {floor:.4f}")

    lod_normals = normal_p99_by_mesh(dumps["raw_full"], dumps["raw_lod"])
    shift_normals = normal_p99_by_mesh(dumps["raw_full"], dumps["raw_shift"])
    report["raw"]["normal_p99_degrees"] = {"lod": lod_normals, "shift": shift_normals}
    for mesh in sorted(set(lod_normals) | set(shift_normals)):
        if mesh not in lod_normals or mesh not in shift_normals:
            failures.append(f"raw: {mesh} has no pixels drawn by the same instance in full detail and "
                            f"{'LOD' if mesh not in lod_normals else 'the shift'}")
            continue
        angle, floor_angle = lod_normals[mesh], shift_normals[mesh]
        print(f"raw: {mesh}'s normals differ by {angle:.2f} degrees at p99, the shift's by {floor_angle:.2f}")
        if angle > floor_angle:
            failures.append(f"raw: {mesh}'s normals differ by {angle:.2f} degrees at p99, more than the shift's {floor_angle:.2f}")

    foliage_full, foliage_lod = coverage_of(dumps["raw_full"], FOLIAGE), coverage_of(dumps["raw_lod"], FOLIAGE)
    change = abs(foliage_lod - foliage_full) / max(foliage_full, 1)
    report["raw"]["foliage_pixels"] = {"full": foliage_full, "lod": foliage_lod}
    print(f"raw: the bushes cover {foliage_lod} pixels with LOD, {foliage_full} at full detail ({change:.3%})")
    if not foliage_full or change > MAX_FOLIAGE_CHANGE:
        failures.append(f"raw: the bushes' coverage changed by {change:.3%} ({foliage_full} to {foliage_lod} pixels)")
    return floor


def check_taa(out: Path, report: dict, failures: list[str]) -> None:
    mean, errors = flip(load_png(out / "taa_full" / "shot.png"), load_png(out / "taa_lod" / "shot.png"))
    p99 = float(np.percentile(errors, 99))
    report["taa"] = {"mean_flip": mean, "p99_flip": p99}
    print(f"TAA: LOD's FLIP against full detail, mean {mean:.4f}, p99 {p99:.4f} (limit {MAX_P99})")
    if p99 >= MAX_P99:
        failures.append(f"TAA: LOD's FLIP p99 against full detail is {p99:.4f}, not under {MAX_P99}")


def flicker_failures(lod_steps: list[float], full_steps: list[float], frames: list[int]) -> list[str]:
    """Frame pairs where LOD's frame-to-frame FLIP is over MAX_FLICKER_RATIO times full detail's."""
    return [f"dolly: frames {f - 1}-{f} change {lod:.4f} with LOD, {full:.4f} at full detail"
            for f, lod, full in zip(frames, lod_steps, full_steps) if lod > full * MAX_FLICKER_RATIO]


def check_dolly(out: Path, floor: float, report: dict, failures: list[str]) -> None:
    frames = list(DOLLY_FRAMES)
    missing = [f for f in frames for run in ("dolly_lod", "dolly_full") if not (out / run / f"frame_{f}.exr").exists()]
    if missing:
        failures.append(f"dolly: {len(missing)} frames weren't saved")
        return
    errors, lod_steps, full_steps = [], [], []
    previous = None
    for f in frames:
        lod, full = load_exr_srgb(out / "dolly_lod" / f"frame_{f}.exr"), load_exr_srgb(out / "dolly_full" / f"frame_{f}.exr")
        errors.append(flip(full, lod)[0])
        if previous is not None:
            lod_steps.append(flip(previous[0], lod)[0])
            full_steps.append(flip(previous[1], full)[0])
        previous = (lod, full)
    report["dolly"] = {"mean_flip": errors, "lod_steps": lod_steps, "full_steps": full_steps}
    ratio = max(lod / max(full, 1e-9) for lod, full in zip(lod_steps, full_steps))
    print(f"dolly: LOD's mean FLIP against full detail {min(errors):.4f} to {max(errors):.4f}; its frame-to-frame "
          f"change at most {ratio:.3f}x full detail's")
    failures += flicker_failures(lod_steps, full_steps, frames[1:])
    over = [f for f, e in zip(frames, errors) if e > floor]
    if over:
        failures.append(f"dolly: LOD's mean FLIP is over the raw noise floor {floor:.4f} on frames {over}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--godot-bin", required=True, help="the custom editor binary")
    parser.add_argument("--out-dir", type=Path, default=REPO / "tests" / "artifacts" / "lod_quality")
    parser.add_argument("--skip-render", action="store_true", help="check the renders already in --out-dir")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    failures = [] if args.skip_render else render(str(Path(args.godot_bin).resolve()), out)
    report: dict = {}
    if not failures:
        floor = check_raw(out, report, failures)
        check_taa(out, report, failures)
        check_dolly(out, floor, report, failures)
    report["failures"] = failures
    (out / "lod_quality.json").write_text(json.dumps(report, indent=2))
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
