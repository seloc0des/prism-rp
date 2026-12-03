"""tests/check_lod_quality.py's checks against hand-made dumps and images."""

import json

import numpy as np

import check_lod_quality as clq

UP, SIDE = [0.5, 1.0, 0.5, 0.0], [1.0, 0.5, 0.5, 0.0]  # encoded +Y and +X normals


def dump(instance: list[list[int]], normals: list[list[list[float]]], names=("Rock", "Bush"), lod_mode=1,
         counters=(4, 4, 4)) -> dict:
    instance = np.array(instance, dtype=np.uint32)
    return {
        "raster": {"width": clq.RESOLUTION[0], "height": clq.RESOLUTION[1], "lod_mode": lod_mode},
        "instance": instance,
        "normals": clq.decode_normals(np.array(normals, dtype=np.float32)),
        "names": list(names),
        "keys": [f"{i:02x}" for i in range(len(names))],
        "counters": np.array(counters, dtype=np.uint32),
    }


E = clq.EMPTY


def test_mesh_names_marks_empty_pixels():
    names = clq.mesh_names(np.array([[0, 1], [E, 1]], dtype=np.uint32), ["Rock", "Bush"])
    assert names.tolist() == [["Rock", "Bush"], ["", "Bush"]]


def test_normal_angles_only_count_pixels_both_runs_draw_with_the_same_instance():
    full = dump([[0, 0], [1, E]], [[UP, UP], [UP, UP]])
    # The rock's second pixel turns 90 degrees; the bush pixel shows the rock instead, so it doesn't count.
    other = dump([[0, 0], [0, E]], [[UP, SIDE], [SIDE, UP]])
    angles = clq.normal_p99_by_mesh(full, other)
    assert set(angles) == {"Rock"}
    assert 85.0 < angles["Rock"] < 90.0  # the 99th percentile of 0 and 90 degrees


def test_coverage_counts_one_meshs_pixels():
    assert clq.coverage_of(dump([[0, 1], [1, E]], [[UP] * 2] * 2), "Bush") == 2


def test_check_dumps_flags_an_unresolved_frame_and_wrong_lod_modes():
    good = dump([[0]], [[UP]])
    dumps = {"raw_lod": good, "raw_full": dump([[0]], [[UP]], lod_mode=0),
             "raw_shift": dump([[0]], [[UP]], lod_mode=0, counters=(4, 0, 4))}
    failures = []
    clq.check_dumps(dumps, failures)
    assert failures == ["raw_shift: 4 pixels covered, 0 resolved, 4 shaded"]
    dumps["raw_full"]["raster"]["lod_mode"] = 1
    failures = []
    clq.check_dumps(dumps, failures)
    assert any("LOD modes" in f for f in failures)


def test_check_dumps_flags_another_resolution():
    small = dump([[0]], [[UP]])
    small["raster"]["width"] = 1280
    failures = []
    clq.check_dumps({"raw_lod": small}, failures)
    assert failures[0].startswith("raw_lod: Track B drew a 1280x1080 view")


def test_flicker_allows_one_percent_over_full_detail():
    assert clq.flicker_failures([0.100, 0.101], [0.100, 0.100], [61, 62]) == []
    assert clq.flicker_failures([0.100, 0.102], [0.100, 0.100], [61, 62]) == [
        "dolly: frames 61-62 change 0.1020 with LOD, 0.1000 at full detail"]


def test_flip_is_zero_for_identical_images_and_grows_with_a_change():
    rng = np.random.default_rng(1)
    image = rng.random((32, 32, 3), dtype=np.float32)
    assert clq.flip(image, image)[0] == 0.0
    changed = image.copy()
    changed[8:16, 8:16] = 1.0 - changed[8:16, 8:16]
    mean, errors = clq.flip(image, changed)
    assert mean > 0.0 and errors.shape == (32, 32) and errors[:8].max() < errors[8:16, 8:16].max()


def test_check_dumps_flags_runs_that_list_instances_differently():
    dumps = {"raw_lod": dump([[0]], [[UP]]), "raw_full": dump([[0]], [[UP]], lod_mode=0),
             "raw_shift": dump([[0]], [[UP]], lod_mode=0)}
    dumps["raw_shift"]["keys"] = list(reversed(dumps["raw_shift"]["keys"]))
    failures = []
    clq.check_dumps(dumps, failures)
    assert len(failures) == 1 and "list Track B's instances differently" in failures[0]


def test_check_dumps_flags_pixels_naming_an_instance_the_dump_lacks():
    failures = []
    clq.check_dumps({"raw_lod": dump([[0, 2]], [[UP, UP]])}, failures)
    assert "raw_lod: pixels name instance 2, past the 2 the dump lists" in failures


def test_read_dump_maps_pixels_to_mesh_names_through_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(clq, "RESOLUTION", (2, 1))
    (tmp_path / "raster.json").write_text(json.dumps({"width": 2, "height": 1, "lod_mode": 1}))
    # Two uint32 per pixel: instance, then meshlet and triangle.
    (tmp_path / "vis.bin").write_bytes(np.array([1, 0, E, 0], dtype="<u4").tobytes())
    (tmp_path / "normal_roughness.bin").write_bytes(np.array([UP, SIDE], dtype="<f4").tobytes())
    (tmp_path / "scene.json").write_text(json.dumps({"instances": [{"mesh": "7", "bytes": "aa"}, {"mesh": "9", "bytes": "bb"}]}))
    (tmp_path / "table.json").write_text(json.dumps({"7": {"name": "Rock"}, "9": {"name": "Bush"}}))
    (tmp_path / "shade_counters.bin").write_bytes(np.array([1, 1, 1, 0], dtype="<u4").tobytes())
    d = clq.read_dump(tmp_path)
    assert clq.mesh_names(d["instance"], d["names"]).tolist() == [["Bush", ""]]
    assert d["keys"] == ["aa", "bb"]
    assert np.allclose(d["normals"][0, 0], [0.0, 1.0, 0.0]) and np.allclose(d["normals"][0, 1], [1.0, 0.0, 0.0])
    assert d["counters"].tolist() == [1, 1, 1]
