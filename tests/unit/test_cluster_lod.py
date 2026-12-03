"""Builds and runs tests/meshlet/test_cluster_lod.cpp against both meshoptimizer copies, as test_meshlet_builder.py
does, and checks the vendored clusterlod.h is meshoptimizer's own."""

import shutil
import subprocess

import pytest

from test_meshlet_builder import MESHOPT_DIRS, REPO, meshopt_sources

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
