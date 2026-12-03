"""tests/check_meshlet_stress.py against hand-made dumps, and the mesh total CI's stress check relies on."""

import json
import sys
from pathlib import Path

import check_meshlet_stress as cms

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import make_meshlet_stress as mms  # noqa: E402

TABLE = {"11": {"name": "Rock", "triangles": 100, "instances": 2}, "12": {"name": "Bush", "triangles": 10, "instances": 1}}


def write(tmp_path: Path, entries: list[dict]) -> tuple[Path, Path]:
    dump = tmp_path / "dump"
    dump.mkdir()
    (dump / "scene.json").write_text(json.dumps({"instances": entries, "materials": []}))
    table = tmp_path / "table.json"
    table.write_text(json.dumps(TABLE))
    return dump, table


def entry(mesh: str, transform: str) -> dict:
    return {"mesh": mesh, "surface": 0, "material": "1", "bytes": transform + "00"}


def test_passes_when_track_b_owns_every_instance(tmp_path):
    dump, table = write(tmp_path, [entry("11", "aa"), entry("11", "bb"), entry("12", "cc")])
    assert cms.check(dump, table, 210) == []


def test_fails_when_track_b_owns_nothing(tmp_path):
    dump, table = write(tmp_path, [])
    failures = cms.check(dump, table, 1)
    assert any("0 of the 2 Rock" in f for f in failures) and any("under" in f for f in failures)


def test_fails_on_a_mesh_the_scene_did_not_place(tmp_path):
    dump, table = write(tmp_path, [entry("11", "aa"), entry("11", "bb"), entry("12", "cc"), entry("99", "dd")])
    assert any("didn't place" in f for f in cms.check(dump, table, 0))


def test_fails_when_one_instance_is_counted_twice(tmp_path):
    dump, table = write(tmp_path, [entry("11", "aa"), entry("11", "aa"), entry("12", "cc")])
    assert any("repeat" in f for f in cms.check(dump, table, 0))


def test_fails_under_the_triangle_floor(tmp_path):
    dump, table = write(tmp_path, [entry("11", "aa"), entry("11", "bb"), entry("12", "cc")])
    assert any("under 211" in f for f in cms.check(dump, table, 211))


def test_fails_clearly_without_a_dump(tmp_path):
    table = tmp_path / "table.json"
    table.write_text(json.dumps(TABLE))
    assert cms.check(tmp_path / "missing", table, 0) == [f"Track B wrote no scene.json in {tmp_path / 'missing'} (did it take the view?)"]


def test_generator_meshes_total_the_ci_floor(tmp_path):
    # engine.yml's stress check requires 757,664 triangles: one of each mesh.
    assert mms.write_glb(mms.build_meshes(), tmp_path / "stress.glb") == 757_664
