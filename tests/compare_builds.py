"""A/B GPU timing of two builds of Prism RP's GDExtension: Lumina's cost in every benchmark scene, the builds timed in
turn over several rounds so that drift and other clients of the GPU hit both alike.

A build is the debug library and the shader sources, which compile at run time. Save each one while it is in place,
then compare them:

    python3 tests/compare_builds.py snapshot before     # the build as it is now
    (change something, rebuild)
    python3 tests/compare_builds.py snapshot after
    python3 tests/compare_builds.py run before after    # tests/run_gpu_validation.py, three rounds of each

`run` puts each build in addons/prism_rp for its timing and the working copy's own build back afterwards, also when a
timing fails or is interrupted. If the process is killed outright, the working copy's build stays saved beside the
others and `restore` puts it back; `run` and `snapshot` refuse to start until then. Builds are saved whole or not at
all, and files are swapped in by rename, so an open editor keeps the library it loaded. Don't edit or rebuild during a
run: what goes back at the end is the build as it was when the run started.

The summary gives each scene's Lumina cost (the telemetry's lumina_cascades_gi median: the sum of its passes' medians
over 32 frames, the measure the 2.40 ms Tier 2 budget uses) as the median of the rounds, every round's value, and each
pass whose median moved. `summary` prints it again for an earlier run.

Close other programs that use the GPU first (a browser, a video): their work lands inside Lumina's passes and makes a
round read up to 0.5 ms high.
"""

from __future__ import annotations

import argparse
import datetime as dt
import filecmp
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIBRARY = Path("addons/prism_rp/bin/libprism_rp.linux.template_debug.x86_64.so")
SHADERS = Path("addons/prism_rp/shaders")
DEFAULT_STORE = REPO / "tests" / "artifacts" / "builds"
WORKING = "_working"     # the working copy's own build, saved while `run` has another in place
PARTIAL = "_partial-"    # prefix of a build being saved; renamed to its name once complete
OLD = "_old-"            # prefix of a build being deleted, renamed out of its name first
TMP_SUFFIX = ".compare-tmp"   # a file being copied in, renamed over its target once complete
MOVED_MS = 0.01          # the smallest change in a pass's median the summary lists
STAGE = "lumina_cascades_gi"
STAGE_PREFIXES = ("lumina_", "svgf_")   # the passes PrismTelemetry counts in that stage


def build_files(root: Path) -> dict[Path, Path]:
    """The build's files under root (a checkout, or a saved build laid out the same way), by path relative to root."""
    files = {p.relative_to(root): p for p in (root / SHADERS).rglob("*") if p.is_file() and not p.name.endswith(TMP_SUFFIX)}
    if (root / LIBRARY).is_file():
        files[LIBRARY] = root / LIBRARY
    return files


def install(source: Path, target: Path) -> None:
    """Makes target's build source's: replaces each file that differs and removes the shader files source lacks."""
    wanted = build_files(source)
    stale = [*((target / SHADERS).rglob(f"*{TMP_SUFFIX}") if (target / SHADERS).is_dir() else []),
             (target / LIBRARY).with_name(LIBRARY.name + TMP_SUFFIX)]
    for path in stale:   # left by a copy that was interrupted
        path.unlink(missing_ok=True)
    for rel in build_files(target).keys() - wanted.keys():
        (target / rel).unlink()
    for rel, path in wanted.items():
        dst = target / rel
        if not (dst.is_file() and filecmp.cmp(path, dst, shallow=False)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + TMP_SUFFIX)
            shutil.copy(path, tmp)
            os.replace(tmp, dst)   # a new file, not the old one rewritten: a process that mapped it keeps its copy


def same_build(a: Path, b: Path) -> bool:
    fa, fb = build_files(a), build_files(b)
    return fa.keys() == fb.keys() and all(filecmp.cmp(fa[rel], fb[rel], shallow=False) for rel in fa)


def set_aside(path: Path) -> Path | None:
    """Renames a saved build out of its name before it is deleted, so that an interrupted delete never leaves half of
    it there to be used. Returns where it went, or None if there was nothing."""
    if not path.exists():
        return None
    aside = path.with_name(OLD + path.name)
    if aside.exists():
        shutil.rmtree(aside)   # an earlier delete that didn't finish; only this tool writes under the store
    path.rename(aside)
    return aside


def save(source: Path, dest: Path) -> None:
    """Saves source's build as dest, whole or not at all: an interrupted save leaves dest as it was."""
    partial = dest.with_name(PARTIAL + dest.name)
    if partial.exists():
        shutil.rmtree(partial)   # an earlier save that didn't finish
    install(source, partial)
    old = set_aside(dest)
    partial.rename(dest)
    if old is not None:
        shutil.rmtree(old)


def refuse_over_working(store: Path) -> None:
    if (store / WORKING).exists():
        raise SystemExit(f"{store / WORKING} is left from a run that didn't finish, and the checkout may hold another "
                         f"build: `python3 tests/compare_builds.py --store {store} restore` puts the working copy's back")


def snapshot(name: str, store: Path, repo: Path = REPO) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9.-]+", name):
        raise SystemExit(f"{name!r}: name a build with letters, digits, dots and dashes")
    refuse_over_working(store)
    if not (repo / LIBRARY).is_file():
        raise SystemExit(f"no {LIBRARY} to save: build first")
    dest = store / name
    save(repo, dest)
    return dest


def restore(store: Path, repo: Path = REPO) -> None:
    working = store / WORKING
    if not working.is_dir():
        raise SystemExit(f"nothing to restore: {working} doesn't exist")
    install(working, repo)
    if not same_build(working, repo):
        raise SystemExit(f"couldn't put the working copy's build back; it is still saved in {working}")
    shutil.rmtree(set_aside(working))


def gpu_busy() -> str:
    """The GPU's utilisation as nvidia-smi reports it, or an empty string without it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def round_log(out_dir: Path) -> Path:
    return out_dir.parent / f"{out_dir.name}.log"   # not with_suffix: build names may hold dots


def time_build(out_dir: Path, forwarded: list[str]) -> None:
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    log = round_log(out_dir)
    with log.open("w") as f:
        subprocess.run([sys.executable, str(REPO / "tests" / "run_gpu_validation.py"), "--configs", "lumina_default",
                        "--skip-gate1", "--out-dir", str(out_dir), *forwarded], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    if not any(out_dir.glob("*/lumina_default/telemetry.json")):
        raise SystemExit(f"the timing wrote no telemetry; see {log}")


def run(names: list[str], rounds: int, store: Path, out: Path, forwarded: list[str], repo: Path = REPO,
        timer=time_build) -> None:
    builds = {name: store / name for name in names}
    missing = [name for name, path in builds.items() if not path.is_dir()]
    if missing:
        raise SystemExit(f"no saved build {', '.join(missing)} in {store}: `snapshot` it first")
    refuse_over_working(store)
    previous = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so a plain kill still restores
    try:
        save(repo, store / WORKING)
        try:
            for r in range(1, rounds + 1):
                for name, build in builds.items():
                    install(build, repo)
                    timer(out / f"{name}_{r}", forwarded)
                    busy = gpu_busy()
                    print(f"round {r}: {name} timed{f' (GPU {busy} busy at the end)' if busy else ''}", flush=True)
        finally:
            restore(store, repo)
            print("the working copy's own build is back in place")
    finally:
        signal.signal(signal.SIGTERM, previous)


def lumina_round(path: Path) -> dict:
    """A round's Lumina stage total and its passes' medians, from one scene's telemetry.json."""
    telemetry = json.loads(path.read_text())
    if "pass_timings_median_ms" not in telemetry:
        raise SystemExit(f"{path} has no stage medians: the build is older than the telemetry this tool reads")
    total = telemetry["pass_timings_median_ms"].get(STAGE)
    passes = {name: t["median_gpu_ms"] for name, t in telemetry.get("subpass_timings", {}).items()
              if name.startswith(STAGE_PREFIXES)}
    if not total or not passes:
        raise SystemExit(f"{path} has no Lumina passes: did that build's shaders compile? See its round's .log")
    return {"total": total, "passes": passes}


def collect(out: Path, names: list[str]) -> dict[str, dict[str, list[dict]]]:
    """scene -> build -> each round's lumina_round(), in round order."""
    if not out.is_dir():
        raise SystemExit(f"{out} doesn't exist")
    found: dict[str, dict[str, list[dict]]] = {}
    for name in names:
        rounds = sorted((d for d in out.iterdir() if d.is_dir() and re.fullmatch(rf"{re.escape(name)}_\d+", d.name)),
                        key=lambda d: int(d.name.rsplit("_", 1)[1]))
        for round_dir in rounds:
            for path in sorted(round_dir.glob("*/lumina_default/telemetry.json")):
                scene = path.parent.parent.name
                found.setdefault(scene, {}).setdefault(name, []).append(lumina_round(path))
    return found


def moved_passes(scene: str, width: int, names: list[str], by_build: dict[str, list[dict]]) -> list[str]:
    """The passes whose median over the rounds moved by MOVED_MS or more between the two builds, or ran in one only."""
    medians = [{p: statistics.median(r["passes"][p] for r in by_build[n] if p in r["passes"])
                for p in {p for r in by_build[n] for p in r["passes"]}} for n in names]
    lines = []
    for p in sorted(medians[0].keys() | medians[1].keys()):
        if p not in medians[1]:
            lines.append(f"  {scene:{width}}{p:30}{medians[0][p]:7.3f} ms, only in {names[0]}")
        elif p not in medians[0]:
            lines.append(f"  {scene:{width}}{p:30}{medians[1][p]:7.3f} ms, only in {names[1]}")
        elif abs(medians[1][p] - medians[0][p]) >= MOVED_MS:
            lines.append(f"  {scene:{width}}{p:30}{medians[0][p]:7.3f} -> {medians[1][p]:.3f} ms")
    return lines


def summary_lines(out: Path, names: list[str]) -> list[str]:
    found = collect(out, names)
    if not found:
        raise SystemExit(f"no timings for {', '.join(names)} in {out}")
    width = max(len(s) for s in found) + 2
    lines = [f"{'scene':{width}}" + "".join(f"{n:>10}" for n in names) + "   each round: " + " | ".join(names)]
    moved = []
    most_rounds = 0
    for scene, by_build in sorted(found.items()):
        totals = {n: [r["total"] for r in by_build.get(n, [])] for n in names}
        most_rounds = max(most_rounds, *(len(t) for t in totals.values()))
        lines.append(f"{scene:{width}}" + "".join(f"{statistics.median(t):10.2f}" if t else f"{'-':>10}" for t in totals.values())
                     + "   " + " | ".join(" ".join(f"{v:.2f}" for v in t) for t in totals.values()))
        if len(names) == 2 and all(by_build.get(n) for n in names):
            moved.extend(moved_passes(scene, width, names, by_build))
    lines.append(f"Lumina's cost in ms ({STAGE}: the sum of its passes' medians), median of up to {most_rounds} rounds.")
    if len(names) == 2:
        lines.append(f"Passes whose median moved by {MOVED_MS} ms or more, {names[0]} -> {names[1]}:" if moved
                     else f"No pass's median moved by {MOVED_MS} ms or more.")
        lines.extend(moved)
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", type=Path, default=DEFAULT_STORE, help=f"Where saved builds live (default {DEFAULT_STORE}).")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("snapshot", help="Save the build in place under a name.")
    s.add_argument("name")
    r = sub.add_parser("run", help="Time two saved builds in turn, then summarise.")
    r.add_argument("builds", nargs=2)
    r.add_argument("--rounds", type=int, default=3)
    r.add_argument("--out", type=Path, default=None, help="Default: tests/artifacts/compare/<timestamp>")
    r.add_argument("--godot-bin", default=None)
    r.add_argument("--scenes", nargs="+", default=None)
    sm = sub.add_parser("summary", help="Summarise an earlier run.")
    sm.add_argument("out", type=Path)
    sm.add_argument("builds", nargs=2)
    sub.add_parser("restore", help="Put back the working copy's build a killed run left saved.")
    args = p.parse_args()

    if args.command == "snapshot":
        print(f"saved the build in place as {snapshot(args.name, args.store)}")
    elif args.command == "restore":
        restore(args.store)
        print("the working copy's own build is back in place")
    elif args.command == "run":
        out = (args.out or REPO / "tests" / "artifacts" / "compare" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
        forwarded = [*(["--godot-bin", args.godot_bin] if args.godot_bin else []), *(["--scenes", *args.scenes] if args.scenes else [])]
        run(args.builds, args.rounds, args.store, out, forwarded)
        print(f"\n{out}")
        print("\n".join(summary_lines(out, args.builds)))
    else:
        print("\n".join(summary_lines(args.out, args.builds)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
