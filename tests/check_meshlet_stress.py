#!/usr/bin/env python3
"""Checks what Track B owns in benchmark scene 06_meshlet_stress: every instance the scene placed, and enough triangles.

Run the scene with --prism-trackb=force --prism-trackb-dump=<dir> --prism-stress-table=<table>, then this. The dump's
scene.json lists one entry per surface Track B owns (in view, after Godot's instance culling), with its mesh's RID; the
table gives each mesh's triangle and instance count. Gate 3 counts the triangles submitted to Track B's culling at the
gate viewpoint, which is the scene's first frame.

Usage: tests/check_meshlet_stress.py --dump <dir> --table <table.json> [--min-triangles 15000000]
Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

GATE3_TRIANGLES = 15_000_000


def check(dump: Path, table_path: Path, min_triangles: int) -> list[str]:
    if not table_path.is_file():
        return [f"the scene wrote no table at {table_path} (are its meshes missing?)"]
    if not (dump / "scene.json").is_file():
        return [f"Track B wrote no scene.json in {dump} (did it take the view?)"]
    table = json.loads(table_path.read_text())
    entries = json.loads((dump / "scene.json").read_text())["instances"]
    owned = Counter(entry["mesh"] for entry in entries)
    failures = []
    # An entry's packed bytes start with its instance's transform, so one instance counted twice would repeat them.
    repeated = len(entries) - len({(entry["mesh"], entry["bytes"]) for entry in entries})
    if repeated:
        failures.append(f"{repeated} of Track B's entries repeat another's instance")
    stranger = sorted(set(owned) - set(table))
    if stranger:
        failures.append(f"Track B owns surfaces of meshes the scene didn't place: {stranger}")
    triangles = 0
    for rid, mesh in table.items():
        count = owned.get(rid, 0)
        triangles += count * mesh["triangles"]
        print(f"{mesh['name']}: Track B owns {count} of {mesh['instances']} instances, {mesh['triangles']} triangles each")
        if count != mesh["instances"]:
            failures.append(f"Track B owns {count} of the {mesh['instances']} {mesh['name']} instances")
    print(f"Track B was submitted {triangles:,} triangles")
    if triangles < min_triangles:
        failures.append(f"{triangles:,} triangles is under {min_triangles:,}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dump", type=Path, required=True, help="the --prism-trackb-dump directory")
    parser.add_argument("--table", type=Path, required=True, help="the --prism-stress-table file")
    parser.add_argument("--min-triangles", type=int, default=GATE3_TRIANGLES,
                        help=f"the fewest triangles Track B may own (default Gate 3's {GATE3_TRIANGLES:,})")
    args = parser.parse_args()
    failures = check(args.dump, args.table, args.min_triangles)
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
