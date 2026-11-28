"""tests/compare_builds.py: saving builds, swapping them into the checkout and back, and the timing summary. The
checkout here is a temporary directory laid out like the repository's."""

import json
from pathlib import Path

import pytest

import compare_builds as cb


def make_build(root, library=b"lib", shaders=None):
    shaders = {"lumina/a.glsl": "a", "include/common.glsl": "c"} if shaders is None else shaders
    (root / cb.LIBRARY).parent.mkdir(parents=True, exist_ok=True)
    (root / cb.LIBRARY).write_bytes(library)
    for rel, text in shaders.items():
        (root / cb.SHADERS / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / cb.SHADERS / rel).write_text(text)
    return root


def shader_texts(root):
    return {str(rel.relative_to(cb.SHADERS)): path.read_text() for rel, path in cb.build_files(root).items() if rel != cb.LIBRARY}


def test_a_snapshot_holds_the_library_and_every_shader(tmp_path):
    repo = make_build(tmp_path / "repo")
    saved = cb.snapshot("before", tmp_path / "store", repo)
    assert cb.same_build(saved, repo)
    assert (saved / cb.LIBRARY).read_bytes() == b"lib"


def test_installing_a_build_replaces_changed_files_and_removes_shaders_it_lacks(tmp_path):
    repo = make_build(tmp_path / "repo", shaders={"lumina/a.glsl": "a", "lumina/extra.glsl": "x"})
    other = make_build(tmp_path / "other", library=b"lib2", shaders={"lumina/a.glsl": "a2", "lumina/new.glsl": "n"})
    cb.install(other, repo)
    assert (repo / cb.LIBRARY).read_bytes() == b"lib2"
    assert shader_texts(repo) == {"lumina/a.glsl": "a2", "lumina/new.glsl": "n"}


def test_a_run_puts_the_working_build_back_even_when_a_timing_fails(tmp_path):
    repo = make_build(tmp_path / "repo", library=b"mine", shaders={"lumina/a.glsl": "edited, not committed"})
    store = tmp_path / "store"
    for name, library in (("before", b"one"), ("after", b"two")):
        cb.snapshot(name, store, make_build(tmp_path / name, library=library))
    seen = []

    def failing_timer(out_dir, forwarded):
        seen.append((repo / cb.LIBRARY).read_bytes())
        if len(seen) == 2:
            raise SystemExit("the timing wrote no telemetry")

    with pytest.raises(SystemExit, match="no telemetry"):
        cb.run(["before", "after"], 3, store, tmp_path / "out", [], repo, timer=failing_timer)
    assert seen == [b"one", b"two"]
    assert (repo / cb.LIBRARY).read_bytes() == b"mine"
    assert shader_texts(repo) == {"lumina/a.glsl": "edited, not committed"}
    assert not (store / cb.WORKING).exists()


def test_a_run_wont_start_over_a_working_build_a_killed_run_left(tmp_path):
    repo = make_build(tmp_path / "repo", library=b"half-swapped")
    store = tmp_path / "store"
    for name in ("before", "after"):
        cb.snapshot(name, store, make_build(tmp_path / name))
    make_build(store / cb.WORKING, library=b"mine")
    with pytest.raises(SystemExit, match="restore"):
        cb.run(["before", "after"], 1, store, tmp_path / "out", [], repo, timer=lambda *_: None)
    cb.restore(store, repo)
    assert (repo / cb.LIBRARY).read_bytes() == b"mine"


def write_round(out, name, round_index, scene, passes):
    """telemetry.json as PrismTelemetry writes it: the stage total is the sum of its lumina_ and svgf_ passes."""
    path = out / f"{name}_{round_index}" / scene / "lumina_default" / "telemetry.json"
    path.parent.mkdir(parents=True)
    stage = sum(v for k, v in passes.items() if k.startswith(("lumina_", "svgf_")))
    path.write_text(json.dumps({"subpass_timings": {k: {"median_gpu_ms": v} for k, v in passes.items()},
                                "pass_timings_median_ms": {"lumina_cascades_gi": stage, "chronos_vpu": 9.0}}))


def test_the_summary_is_the_median_round_of_lumina_passes_and_lists_what_moved(tmp_path):
    for r, (trace, albedo) in enumerate([(1.0, 0.20), (1.4, 0.21), (1.1, 0.19)], start=1):
        write_round(tmp_path, "before", r, "04_dynamic_sponza", {"lumina_trace": trace, "lumina_albedo": albedo, "chronos_taau": 9.0})
        write_round(tmp_path, "after", r, "04_dynamic_sponza", {"lumina_trace": trace, "lumina_albedo": albedo - 0.1, "chronos_taau": 9.0})
    lines = cb.summary_lines(tmp_path, ["before", "after"])
    sponza = next(line for line in lines if line.startswith("04_dynamic_sponza"))
    assert sponza.split()[1:3] == ["1.29", "1.19"]          # trace + albedo, median of the rounds; Chronos left out
    assert "1.20 1.61 1.29 | 1.10 1.51 1.19" in sponza       # each round, in order
    moved = [line for line in lines if line.startswith("  ")]   # the moved-pass lines are indented
    assert len(moved) == 1 and "lumina_albedo" in moved[0] and "0.200 -> 0.100" in moved[0]


def test_the_summary_counts_the_denoiser_and_lists_passes_only_one_build_ran(tmp_path):
    write_round(tmp_path, "before", 1, "02_foliage_overdraw", {"lumina_trace": 1.0, "svgf_atrous": 0.4})
    write_round(tmp_path, "after", 1, "02_foliage_overdraw", {"lumina_trace": 1.0, "lumina_new": 0.05})
    lines = cb.summary_lines(tmp_path, ["before", "after"])
    foliage = next(line for line in lines if line.startswith("02_foliage_overdraw"))
    assert foliage.split()[1:3] == ["1.40", "1.05"]
    assert any("svgf_atrous" in line and "only in before" in line for line in lines)
    assert any("lumina_new" in line and "only in after" in line for line in lines)


def test_a_round_whose_build_drew_no_lumina_passes_is_an_error_not_zero(tmp_path):
    # A build whose shaders don't compile still writes telemetry, without Lumina in it.
    write_round(tmp_path, "before", 1, "01_cornell_box", {"lumina_trace": 1.0})
    write_round(tmp_path, "broken", 1, "01_cornell_box", {"chronos_taau": 9.0})
    with pytest.raises(SystemExit, match="no Lumina passes"):
        cb.summary_lines(tmp_path, ["before", "broken"])


def interrupt_copy_after(monkeypatch, copies):
    real_copy = cb.shutil.copy
    count = [0]

    def copy(src, dst):
        count[0] += 1
        if count[0] > copies:
            raise KeyboardInterrupt
        return real_copy(src, dst)

    monkeypatch.setattr(cb.shutil, "copy", copy)


def test_a_run_interrupted_while_saving_the_working_build_leaves_the_checkout_alone(tmp_path, monkeypatch):
    shaders = {f"lumina/s{i}.glsl": f"edited {i}" for i in range(5)}
    repo = make_build(tmp_path / "repo", library=b"mine", shaders=shaders)
    store = tmp_path / "store"
    for name in ("before", "after"):
        cb.snapshot(name, store, make_build(tmp_path / name))
    interrupt_copy_after(monkeypatch, 2)
    with pytest.raises(KeyboardInterrupt):
        cb.run(["before", "after"], 1, store, tmp_path / "out", [], repo, timer=lambda *_: None)
    monkeypatch.undo()
    assert not (store / cb.WORKING).exists()
    assert (repo / cb.LIBRARY).read_bytes() == b"mine" and shader_texts(repo) == shaders
    cb.run(["before", "after"], 1, store, tmp_path / "out", [], repo, timer=lambda *_: None)   # not refused
    assert (repo / cb.LIBRARY).read_bytes() == b"mine" and shader_texts(repo) == shaders


def interrupt_rmtree(monkeypatch):
    """shutil.rmtree in compare_builds deletes three files, then is interrupted."""
    def rmtree(path, *args, **kwargs):
        for f in sorted(p for p in Path(path).rglob("*") if p.is_file())[:3]:
            f.unlink()
        raise KeyboardInterrupt

    monkeypatch.setattr(cb.shutil, "rmtree", rmtree)


def test_a_restore_interrupted_while_deleting_the_saved_build_leaves_nothing_half_deleted_to_restore(tmp_path, monkeypatch):
    shaders = {f"lumina/s{i}.glsl": f"edited {i}" for i in range(5)}
    repo = make_build(tmp_path / "repo", library=b"mine", shaders=shaders)
    store = tmp_path / "store"
    for name in ("before", "after"):
        cb.snapshot(name, store, make_build(tmp_path / name))

    def interrupted_timer(out_dir, forwarded):
        interrupt_rmtree(monkeypatch)   # a second Ctrl-C, while the first one's restore cleans up
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cb.run(["before", "after"], 1, store, tmp_path / "out", [], repo, timer=interrupted_timer)
    monkeypatch.undo()
    if (store / cb.WORKING).exists():
        cb.restore(store, repo)   # what the refusal tells the developer to do
    assert (repo / cb.LIBRARY).read_bytes() == b"mine" and shader_texts(repo) == shaders
    cb.run(["before", "after"], 1, store, tmp_path / "out", [], repo, timer=lambda *_: None)   # not refused


def test_a_snapshot_interrupted_while_deleting_the_build_it_replaces_still_saves_the_new_one(tmp_path, monkeypatch):
    store = tmp_path / "store"
    cb.snapshot("before", store, make_build(tmp_path / "first", library=b"one"))
    second = make_build(tmp_path / "second", library=b"two", shaders={"lumina/a.glsl": "b", "lumina/c.glsl": "c"})
    interrupt_rmtree(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        cb.snapshot("before", store, second)
    monkeypatch.undo()
    assert cb.same_build(store / "before", second)


def test_an_interrupted_snapshot_keeps_the_build_saved_before_under_that_name(tmp_path, monkeypatch):
    store = tmp_path / "store"
    first = make_build(tmp_path / "first", library=b"one")
    cb.snapshot("before", store, first)
    interrupt_copy_after(monkeypatch, 1)
    with pytest.raises(KeyboardInterrupt):
        cb.snapshot("before", store, make_build(tmp_path / "second", library=b"two", shaders={"lumina/a.glsl": "b"}))
    assert cb.same_build(store / "before", first)


def test_a_snapshot_wont_save_while_a_killed_run_has_another_build_in_place(tmp_path):
    store = tmp_path / "store"
    make_build(store / cb.WORKING, library=b"mine")
    with pytest.raises(SystemExit, match="restore"):
        cb.snapshot("after", store, make_build(tmp_path / "repo", library=b"half-swapped"))


def test_installing_a_build_replaces_files_instead_of_rewriting_them(tmp_path):
    # An editor open on the project has the library mapped; rewriting that file in place can crash it.
    repo = make_build(tmp_path / "repo", library=b"lib")
    inode = (repo / cb.LIBRARY).stat().st_ino
    cb.install(make_build(tmp_path / "other", library=b"lib2"), repo)
    assert (repo / cb.LIBRARY).read_bytes() == b"lib2" and (repo / cb.LIBRARY).stat().st_ino != inode
    assert not list(repo.rglob(f"*{cb.TMP_SUFFIX}"))


def test_installing_a_build_clears_files_an_interrupted_copy_left(tmp_path):
    repo = make_build(tmp_path / "repo")
    leftovers = [repo / cb.SHADERS / f"lumina/a.glsl{cb.TMP_SUFFIX}", (repo / cb.LIBRARY).with_name(cb.LIBRARY.name + cb.TMP_SUFFIX)]
    for f in leftovers:
        f.write_text("half")
    cb.install(make_build(tmp_path / "other"), repo)
    assert not any(f.exists() for f in leftovers)


def test_round_logs_of_build_names_with_dots_dont_collide(tmp_path):
    assert cb.round_log(tmp_path / "v1.2_1") != cb.round_log(tmp_path / "v1.3_1")


def test_build_names_cant_reach_outside_the_store(tmp_path):
    repo = make_build(tmp_path / "repo")
    for name in ("../escape", cb.WORKING, "a_1"):
        with pytest.raises(SystemExit, match="name a build"):
            cb.snapshot(name, tmp_path / "store", repo)
