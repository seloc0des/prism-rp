"""Every compute shader's push-constant block, or uniform block, must match the C++ struct the host uploads.

Godot rejects a push-constant upload whose size differs from the shader's block, and a mismatch in
layout silently scrambles parameters. The shader side comes from glslang's reflection; the C++ side
from the static_asserts next to each struct.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

SHADER_ROOT = REPO / "addons" / "prism_rp" / "shaders"
INCLUDE_DIR = SHADER_ROOT / "include"
CHRONOS_H = REPO / "addons/prism_rp/include/prism_rp/chronos_vpu_effect.h"
LUMINA_H = REPO / "addons/prism_rp/include/prism_rp/lumina_cascades_effect.h"
RD_UTILS_H = REPO / "addons/prism_rp/include/prism_rp/prism_rd_utils.h"
MIRROR_H = REPO / "addons/prism_rp/include/prism_rp/lumina_scene_mirror.h"
TRACK_B_RASTER_H = REPO / "engine/modules/prism_rp/prism_track_b_raster.h"
TRACK_B_SHADE_H = REPO / "engine/modules/prism_rp/prism_track_b_shade.h"

SHADER_TO_STRUCT = {
    "chronos_dilate_velocity": (CHRONOS_H, "DilateVelocityPushConstants"),
    "chronos_reactive_mask": (CHRONOS_H, "ReactiveMaskPushConstants"),
    "chronos_taau": (CHRONOS_H, "TAAUPushConstants"),
    "chronos_fft_bloom_horizontal": (CHRONOS_H, "FFTForwardHorizPushConstants"),
    "chronos_fft_bloom_vertical": (CHRONOS_H, "FFTVerticalKernelPushConstants"),
    "chronos_fft_bloom_inv_horizontal": (CHRONOS_H, "FFTInvHorizPushConstants"),
    "chronos_aces2_odt": (CHRONOS_H, "CompositePushConstants"),
    "lumina_rc_trace": (LUMINA_H, "TracePushConstants"),
    "lumina_radiance_downsample": (LUMINA_H, "DownsamplePushConstants"),
    "lumina_radiance_copy": (LUMINA_H, "RadianceCopyPushConstants"),
    "lumina_rc_merge": (LUMINA_H, "MergePushConstants"),
    "lumina_rc_integrate": (LUMINA_H, "IntegratePushConstants"),
    "lumina_svgf_temporal": (LUMINA_H, "TemporalPushConstants"),
    "lumina_svgf_atrous": (LUMINA_H, "AtrousPushConstants"),
    "lumina_composite": (LUMINA_H, "CompositePushConstants"),
    "lumina_rt_albedo": (LUMINA_H, "RtAlbedoPushConstants"),
    "prism_copy": (RD_UTILS_H, "PushConstants"),
    "lumina_ws_classify": (LUMINA_H, "WorldPushConstants"),
    "lumina_ws_update": (LUMINA_H, "WorldPushConstants"),
    "lumina_ws_update_rt": (LUMINA_H, "WorldPushConstants"),
    "lumina_ws_irradiance": (LUMINA_H, "WorldPushConstants"),
    "lumina_ws_merge": (LUMINA_H, "WorldPushConstants"),
    "lumina_scene_deform": (MIRROR_H, "DeformPushConstants"),
    "vis_hi_z_build": (TRACK_B_RASTER_H, "HiZPushConstants"),
    "vis_debug_view": (TRACK_B_RASTER_H, "DebugViewPushConstants"),
}

# Shaders whose parameters come in a uniform buffer instead: (header, struct, block name in the shader).
SHADER_TO_UBO = {
    "vis_cull_meshlets": (TRACK_B_RASTER_H, "VisibilityCullUBO", "CullUniformBlock"),
    "vis_tile_classify": (TRACK_B_SHADE_H, "VisibilityShadeUBO", "ShadeUniformBlock"),
    "vis_resolve_normal_roughness": (TRACK_B_SHADE_H, "VisibilityShadeUBO", "ShadeUniformBlock"),
    "vis_shade_materials": (TRACK_B_SHADE_H, "VisibilityShadeUBO", "ShadeUniformBlock"),
}

# Shaders the host dispatches with neither push constants nor a uniform block, so there is nothing to compare.
NO_PARAMETERS = {
    "vis_dump_copy",
}

# Track B drafts (visibility buffer, virtual shadow pages; see docs/TRACK_B_SHADERS.md). No C++ dispatches
# them yet, so there is no struct to compare against. When host code for one lands, move it from here to
# SHADER_TO_STRUCT or SHADER_TO_UBO; test_unhosted_list_is_current fails until you do.
UNHOSTED = {
    "vsp_clear_pages",
    "vsp_cull_meshlets",
    "vsp_page_request_and_invalidate",
    "vsp_raster_pages",
    "vsp_sample_shadows",
}

ALL_SHADERS = sorted(p for p in SHADER_ROOT.rglob("*.comp.glsl"))
SHADERS = [p for p in ALL_SHADERS if p.name.removesuffix(".comp.glsl") not in UNHOSTED]
# The GDExtension's sources and the engine module's, where Track B's host code goes.
CPP_SOURCES = sorted(p for d in ("addons/prism_rp/src", "addons/prism_rp/include", "engine/modules/prism_rp")
                     for p in (REPO / d).rglob("*") if p.suffix in (".cpp", ".h"))


def cpp_struct_sizes(header: Path) -> dict[str, int]:
    return {name: int(size) for name, size in re.findall(r"static_assert\(sizeof\((\w+)\)\s*==\s*(\d+)\)", header.read_text())}


def reflection(shader: Path) -> str:
    return subprocess.run(
        ["glslangValidator", "-V", "-q", "--target-env", "vulkan1.3", "-S", "comp", f"-I{INCLUDE_DIR}", str(shader), "-o", "/dev/null"],
        capture_output=True, text=True, check=True,
    ).stdout


def shader_push_constant_size(shader: Path) -> int:
    m = re.search(r"^\s*\w*PushConstants: .*?size (\d+)", reflection(shader), re.M)
    assert m, f"no PushConstants block reflected for {shader.name}"
    return int(m.group(1))


def shader_uniform_block_size(shader: Path, block: str) -> int:
    m = re.search(rf"^\s*{block}: .*?size (\d+)", reflection(shader), re.M)
    assert m, f"no {block} uniform block reflected for {shader.name}"
    return int(m.group(1))


def stem(shader: Path) -> str:
    return shader.name.removesuffix(".comp.glsl")


def test_every_shader_is_mapped():
    unmapped = [s.name for s in SHADERS if stem(s) not in SHADER_TO_STRUCT and stem(s) not in SHADER_TO_UBO and stem(s) not in NO_PARAMETERS]
    assert not unmapped, f"add these shaders to SHADER_TO_STRUCT, SHADER_TO_UBO or NO_PARAMETERS: {unmapped}"


def test_unhosted_list_is_current():
    stems = {p.name.removesuffix(".comp.glsl") for p in ALL_SHADERS}
    assert UNHOSTED <= stems, f"UNHOSTED names shaders that don't exist: {sorted(UNHOSTED - stems)}"
    mapped = SHADER_TO_STRUCT.keys() | SHADER_TO_UBO.keys()
    assert not UNHOSTED & mapped, f"in both UNHOSTED and a mapping: {sorted(UNHOSTED & mapped)}"
    cpp = "\n".join(p.read_text() for p in CPP_SOURCES)
    hosted = sorted(s for s in UNHOSTED if f"{s}.comp.glsl" in cpp)
    assert not hosted, f"C++ now loads {hosted}: move them from UNHOSTED to SHADER_TO_STRUCT or SHADER_TO_UBO"


@pytest.mark.skipif(shutil.which("glslangValidator") is None, reason="glslangValidator not installed")
@pytest.mark.parametrize("shader", [s for s in SHADERS if stem(s) in SHADER_TO_STRUCT], ids=lambda p: p.name)
def test_push_constant_size_matches_cpp(shader):
    header, struct = SHADER_TO_STRUCT[stem(shader)]
    sizes = cpp_struct_sizes(header)
    assert struct in sizes, f"{struct} has no static_assert(sizeof(...)) in {header.name}"
    assert shader_push_constant_size(shader) == sizes[struct]


@pytest.mark.skipif(shutil.which("glslangValidator") is None, reason="glslangValidator not installed")
@pytest.mark.parametrize("shader", [s for s in SHADERS if stem(s) in SHADER_TO_UBO], ids=lambda p: p.name)
def test_uniform_block_size_matches_cpp(shader):
    header, struct, block = SHADER_TO_UBO[stem(shader)]
    sizes = cpp_struct_sizes(header)
    assert struct in sizes, f"{struct} has no static_assert(sizeof(...)) in {header.name}"
    assert shader_uniform_block_size(shader, block) == sizes[struct]


@pytest.mark.skipif(shutil.which("glslangValidator") is None, reason="glslangValidator not installed")
@pytest.mark.parametrize("shader", [s for s in SHADERS if stem(s) in NO_PARAMETERS], ids=lambda p: p.name)
def test_parameterless_shader_has_no_parameters(shader):
    blocks = reflection(shader).split("Uniform block reflection:")[1].split("Buffer variable reflection:")[0].strip()
    assert not blocks, f"{shader.name} declares {blocks}: map it in SHADER_TO_STRUCT or SHADER_TO_UBO"


def test_cull_chunk_size_matches_host():
    """The host's chunks hold up to CULL_GROUP_SIZE meshlets, and vis_cull_meshlets culls PRISM_CULL_CHUNK_MESHLETS
    per workgroup; a mismatch skips meshlets. A chunk must also fit a mesh-dispatch row for the host's cap to hold."""
    glsl = (SHADER_ROOT / "include/visibility_common.glsl").read_text()
    cpp = (REPO / "engine/modules/prism_rp/prism_track_b_raster.cpp").read_text()
    chunk = int(re.search(r"#define PRISM_CULL_CHUNK_MESHLETS (\d+)u", glsl).group(1))
    width = int(re.search(r"PRISM_MESH_DISPATCH_WIDTH = (\d+)u;", glsl).group(1))
    host = int(re.search(r"constexpr uint32_t CULL_GROUP_SIZE = (\d+);", cpp).group(1))
    assert chunk == host
    assert chunk <= width
