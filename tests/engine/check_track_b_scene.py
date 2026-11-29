#!/usr/bin/env python3
"""Checks the buffers Track B's renderer packed (its --prism-trackb-dump) against what track_b_scene.gd expected.

The expected bytes come from the shader harness's struct packers in tests/shader_harness/track_b.py, so the C++
layouts, the Python ones and, through the harness tests, the GLSL ones have to agree. Also checks that Forward+ drew
exactly as many objects fewer as Track B took surfaces.

Usage: check_track_b_scene.py <expected.json> <dump.json> <objects with Track B off> <objects with it forced on>
Exits 0 and prints PASS, or prints each failure and exits 1.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shader_harness"))
import track_b  # noqa: E402

INSTANCE_SIZE = 160
MATERIAL_SIZE = 80
TEXTURE_SLOTS = 256


def world_matrix(values: list[float]) -> np.ndarray:
    m = np.identity(4, dtype=np.float32)
    for column in range(3):
        m[:3, column] = values[column * 3:column * 3 + 3]
    m[:3, 3] = values[9:12]
    return m


def without_negative_zeros(raw: bytes) -> bytes:
    """An instance with its matrices' -0.0s made 0.0: GDScript's JSON drops the sign, and they're equal anyway."""
    matrices = np.frombuffer(raw[:128], dtype="<f4") + np.float32(0.0)
    return matrices.astype("<f4").tobytes() + raw[128:]


def instance_fields(raw: bytes) -> tuple[int, int, int, int, int]:
    return struct.unpack_from("<5I", raw, 128)


def material_textures(raw: bytes) -> tuple[int, int, int, int]:
    return struct.unpack_from("<4I", raw, 48)


def check_scene(expected: dict, dump: dict, failures: list[str]) -> int:
    instances = [(entry, without_negative_zeros(bytes.fromhex(entry["bytes"]))) for entry in dump["instances"]]
    materials = [bytes.fromhex(m) for m in dump["materials"]]
    slots = dump["textures"]
    owned = expected["owned"]

    if len(instances) != len(owned):
        failures.append(f"Track B took {len(instances)} surfaces, expected {len(owned)}: "
                        + ", ".join(e["label"] for e in owned))
    if any(len(raw) != INSTANCE_SIZE for _, raw in instances) or any(len(m) != MATERIAL_SIZE for m in materials):
        failures.append("a packed instance or material has the wrong size")
        return len(owned)

    slot_keys = [(s["texture"], s["filter"], s["repeat"]) for s in slots]
    if len(set(slot_keys)) != len(slot_keys):
        failures.append("two texture slots hold the same texture, sampled the same way")

    used = set()
    material_ids = {}
    ranges = {}
    for e in owned:
        world = world_matrix(e["basis_and_origin"])
        world_bytes = without_negative_zeros(track_b.mat(world) + bytes(96))[:64]
        matches = [i for i, (d, raw) in enumerate(instances) if i not in used and d["mesh"] == e["mesh"]
                   and d["surface"] == e["surface"] and d["material"] == e["material"] and raw[:64] == world_bytes]
        if len(matches) != 1:
            failures.append(f"{e['label']}: {len(matches)} packed instances match it, expected 1")
            continue
        used.add(matches[0])
        raw = instances[matches[0]][1]
        meshlet_offset, meshlet_count, vertex_base, material_id, flags = instance_fields(raw)

        packed = without_negative_zeros(
            track_b.gpu_instance(world, meshlet_offset, e["meshlet_count"], vertex_base, material_id, e["flags"]))
        if raw != packed:
            failures.append(f"{e['label']}: instance {raw.hex()} != {packed.hex()} (count {meshlet_count}, flags {flags})")

        key = (e["mesh"], e["surface"])
        span = (meshlet_offset, meshlet_count, vertex_base, e["vertex_count"])
        if ranges.setdefault(key, span) != span:
            failures.append(f"{e['label']}: two instances of one surface point at different meshlets")
        if material_ids.setdefault(e["material"], material_id) != material_id:
            failures.append(f"{e['label']}: one material has two material ids")
        if material_id >= len(materials):
            failures.append(f"{e['label']}: material id {material_id} is past the {len(materials)} materials")
            continue
        check_material(e, materials[material_id], slots, failures)

    if len(set(material_ids.values())) != len(material_ids):
        failures.append("two materials share a material id")
    if len(materials) != len(material_ids):
        failures.append(f"{len(materials)} materials were packed, expected {len(material_ids)}")
    wanted_slots = {(t["texture"], t["filter"], t["repeat"]) for e in owned for t in e["material_values"]["textures"] if t}
    if len(slots) != len(wanted_slots):
        failures.append(f"{len(slots)} texture slots were filled, expected {len(wanted_slots)}")
    check_slots_used(materials, slots, failures)
    check_disjoint({key: (offset, count) for key, (offset, count, _, _) in ranges.items()}, "meshlets", failures)
    check_disjoint({key: (base, vertices) for key, (_, _, base, vertices) in ranges.items()}, "vertices", failures)
    return len(owned)


def check_material(e: dict, raw: bytes, slots: list[dict], failures: list[str]) -> None:
    v = e["material_values"]
    indices = material_textures(raw)
    for which, (index, want) in enumerate(zip(indices, v["textures"])):
        if want is None:
            if index != track_b.INVALID_TEX:
                failures.append(f"{e['label']}: texture {which} is slot {index}, expected none")
        elif index >= len(slots) or slots[index] != want:
            got = slots[index] if index < len(slots) else f"slot {index}"
            failures.append(f"{e['label']}: texture {which} is {got}, expected {want}")

    # The renderer multiplies in float32, so this does too.
    emissive = [float(np.float32(c) * np.float32(v["emission_energy"])) for c in v["emission"]]
    packed = track_b.gpu_material(base_color=v["base_color"], emissive=emissive, roughness=v["roughness"],
                                  metallic=v["metallic"], ao_strength=v["ao_strength"], alpha_cutoff=v["alpha_cutoff"],
                                  normal_scale=v["normal_scale"], tex=indices, flags=v["flags"])
    if raw != packed:
        failures.append(f"{e['label']}: material {raw.hex()} != {packed.hex()}")


def check_disjoint(ranges: dict, what: str, failures: list[str]) -> None:
    spans = sorted((offset, offset + count, key) for key, (offset, count) in ranges.items())
    for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
        if start < end:
            failures.append(f"surfaces {a} and {b} share {what}")


def check_slots_used(materials: list[bytes], slots: list[dict], failures: list[str]) -> None:
    """A material that doesn't fit must leave no slot behind: every slot belongs to a packed material."""
    used = {i for m in materials for i in material_textures(m) if i != track_b.INVALID_TEX}
    if used != set(range(len(slots))):
        failures.append(f"texture slots {sorted(set(range(len(slots))) - used)} belong to no packed material")


def check_overflow(expected: dict, dump: dict, failures: list[str]) -> int:
    each = expected["textures_each"]
    fitting = TEXTURE_SLOTS // each
    if len(dump["instances"]) != fitting or len(dump["materials"]) != fitting:
        failures.append(f"{len(dump['instances'])} instances and {len(dump['materials'])} materials were packed "
                        f"from {expected['candidates']} candidates, expected {fitting} of each")
    if len(dump["textures"]) != fitting * each:
        failures.append(f"{len(dump['textures'])} texture slots were filled, expected {fitting * each}")
    check_slots_used([bytes.fromhex(m) for m in dump["materials"]], dump["textures"], failures)
    return fitting


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    expected = json.loads(Path(sys.argv[1]).read_text())
    dump = json.loads(Path(sys.argv[2]).read_text())
    objects_off, objects_force = int(sys.argv[3]), int(sys.argv[4])

    failures: list[str] = []
    owned = check_overflow(expected, dump, failures) if expected["overflow"] else check_scene(expected, dump, failures)
    if objects_off - objects_force != owned:
        failures.append(f"Forward+ drew {objects_off} objects with Track B off and {objects_force} with it on, "
                        f"expected {owned} fewer")

    for failure in failures:
        print(f"FAIL: {failure}")
    print("PASS" if not failures else "FAIL")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
