"""tools/make_meshlet_stress.py: the bush's leaf material and texture, which scene 06 draws the bushes with."""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import make_meshlet_stress as ms  # noqa: E402


def read_gltf_json(glb: Path) -> dict:
    data = glb.read_bytes()
    length, kind = struct.unpack_from("<II", data, 12)
    assert kind == 0x4E4F534A
    return json.loads(data[20:20 + length])


def linear_to_srgb(c: float) -> float:
    """What Godot's glTF import does to a base colour factor."""
    return 12.92 * c if c < 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def write_bush(tmp_path: Path) -> tuple[Path, dict]:
    out = tmp_path / "stress.glb"
    ms.write_glb({"Bush": ms.bush(cards=4, seed=5), "RockA": ms.rock(1, seed=11, squash=0.7)}, out)
    return out, read_gltf_json(out)


def test_the_bush_carries_a_leaf_material_godot_imports_with_the_scene_tint(tmp_path):
    _, gltf = write_bush(tmp_path)
    bush, rock = (m["primitives"][0] for m in gltf["meshes"])
    assert "material" not in rock
    material = gltf["materials"][bush["material"]]
    assert (material["alphaMode"], material["alphaCutoff"], material["doubleSided"]) == ("MASK", 0.5, True)
    pbr = material["pbrMetallicRoughness"]
    np.testing.assert_allclose([linear_to_srgb(c) for c in pbr["baseColorFactor"][:3]], ms.LEAF_TINT, atol=1e-12)
    assert pbr["baseColorFactor"][3] == 1.0
    assert (pbr["metallicFactor"], pbr["roughnessFactor"]) == (0.0, ms.LEAF_ROUGHNESS)


def test_the_leaf_texture_is_a_png_beside_the_glb_with_a_binary_alpha_leaf(tmp_path):
    out, gltf = write_bush(tmp_path)
    material = gltf["materials"][0]
    image = gltf["images"][gltf["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
    png = out.parent / image["uri"]
    assert png.name == "stress_leaf.png"
    with Image.open(png) as leaf:
        assert (leaf.mode, leaf.size) == ("RGBA", (ms.LEAF_TEXTURE_SIZE, ms.LEAF_TEXTURE_SIZE))
        rgba = np.asarray(leaf)
    np.testing.assert_array_equal(rgba, ms.leaf_rgba(ms.LEAF_TEXTURE_SIZE))
    assert (rgba[..., :3] == 255).all()
    assert set(np.unique(rgba[..., 3])) == {0, 255}
    # A leaf down the middle: opaque at the centre, transparent at the corners and the top and bottom rows.
    centre = ms.LEAF_TEXTURE_SIZE // 2
    assert rgba[centre, centre, 3] == 255
    assert rgba[[0, 0, -1, -1], [0, -1, 0, -1], 3].tolist() == [0, 0, 0, 0]
    assert not rgba[[0, -1], :, 3].any()
