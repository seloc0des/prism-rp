"""Builds and runs tests/meshlet/test_cluster_lod.cpp against both meshoptimizer copies, and checks the vendored
clusterlod.h is meshoptimizer's own."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# The GDExtension builds against the repo's submodule (src/ layout). The engine module builds the same builder against
# Godot's own copy (a flat directory, patched to the same version by engine/patches/0013), so the tests run against both.
MESHOPT_DIRS = {
    "submodule": REPO / "thirdparty" / "meshoptimizer" / "src",
    "godot": REPO / "engine" / "godot" / "thirdparty" / "meshoptimizer",
}


def meshopt_sources(name):
    """The meshoptimizer files the build links. For Godot's copy that is what its modules/meshoptimizer builds, plus
    the meshletutils.cpp the prism module adds (engine/modules/prism_rp/SCsub)."""
    directory = MESHOPT_DIRS[name]
    if name == "submodule":
        return sorted(directory.glob("*.cpp"))
    scsub = (REPO / "engine" / "godot" / "modules" / "meshoptimizer" / "SCsub").read_text()
    listed = re.search(r"thirdparty_sources = \[(.*?)\]", scsub, re.DOTALL).group(1)
    return [directory / f for f in re.findall(r'"([\w]+\.cpp)"', listed)] + [directory / "meshletutils.cpp"]


VENDORED = REPO / "addons/prism_rp/thirdparty/clusterlod/clusterlod.h"
UPSTREAM = REPO / "thirdparty/meshoptimizer/demo/clusterlod.h"


@pytest.mark.parametrize("name", MESHOPT_DIRS)
def test_cluster_lod_builder(tmp_path, name):
    meshopt = MESHOPT_DIRS[name]
    if shutil.which("g++") is None or not (meshopt / "meshoptimizer.h").exists():
        pytest.skip(f"needs g++ and the {name} meshoptimizer sources")
    exe = tmp_path / "test_cluster_lod"
    sources = [REPO / "tests/meshlet/test_cluster_lod.cpp", REPO / "addons/prism_rp/src/meshlet/cluster_lod_builder.cpp",
               REPO / "addons/prism_rp/src/meshlet/cluster_lod_impl.cpp", *meshopt_sources(name)]
    build = subprocess.run(["g++", "-std=c++20", "-O2", f"-I{REPO / 'addons/prism_rp/include'}", f"-I{meshopt}",
                            *map(str, sources), "-o", str(exe)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    print(run.stdout)
    assert run.returncode == 0, run.stderr


def test_vendored_clusterlod_matches_meshoptimizer():
    if not UPSTREAM.exists():
        pytest.skip("needs the thirdparty/meshoptimizer submodule")
    assert VENDORED.read_bytes() == UPSTREAM.read_bytes(), "update the copy with the submodule"
