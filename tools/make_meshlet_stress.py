#!/usr/bin/env python3
"""Writes the meshes of benchmark scene 06_meshlet_stress as one binary glTF.

The scene reaches Gate 3's 15M triangles by placing many instances of a few dense meshes, so the file holds about
760k triangles: two rocks and a boulder (displaced icospheres), a fluted column, and a bush of leaf cards for Track B's
alpha-tested path, with its leaf material and texture (written beside the .glb as <name>_leaf.png). Every mesh is a
node of its own, so Godot imports each as its own ArrayMesh with Track B meshlets. Every run writes the same meshes
and triangle counts (vertex positions may differ in the last bit between machines, with numpy's SIMD paths); the
files aren't committed, so run this before importing the project.

Usage: tools/make_meshlet_stress.py [--out project/benchmarks/meshes/meshlet_stress.glb]
Needs numpy.
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "project" / "benchmarks" / "meshes" / "meshlet_stress.glb"


# --------------------------------------------------------------------------- shapes

def icosphere(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere: (positions, triangles), counter-clockwise seen from outside."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    verts = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                      [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=np.float64)
    tris = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                     [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                     [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(subdivisions):
        edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        mids = verts[unique[:, 0]] + verts[unique[:, 1]]
        mids /= np.linalg.norm(mids, axis=1, keepdims=True)
        mid = len(verts) + inverse.reshape(3, -1)  # midpoint of edge (0,1), (1,2), (2,0) per triangle
        verts = np.concatenate([verts, mids])
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = mid
        tris = np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1),
                               np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])
    return verts, tris


def value_noise(p: np.ndarray, seed: int) -> np.ndarray:
    """Smooth 3D value noise in [-1, 1] at each row of p."""
    cell = np.floor(p).astype(np.int64)
    f = p - cell
    f = f * f * (3.0 - 2.0 * f)

    def corner(offset: tuple[int, int, int]) -> np.ndarray:
        c = cell + np.array(offset)
        h = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (seed * 2654435761)
        h = (h ^ (h >> 13)) * 1274126177
        return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float64) / 32767.5 - 1.0

    x0 = corner((0, 0, 0)) + f[:, 0] * (corner((1, 0, 0)) - corner((0, 0, 0)))
    x1 = corner((0, 1, 0)) + f[:, 0] * (corner((1, 1, 0)) - corner((0, 1, 0)))
    x2 = corner((0, 0, 1)) + f[:, 0] * (corner((1, 0, 1)) - corner((0, 0, 1)))
    x3 = corner((0, 1, 1)) + f[:, 0] * (corner((1, 1, 1)) - corner((0, 1, 1)))
    y0 = x0 + f[:, 1] * (x1 - x0)
    y1 = x2 + f[:, 1] * (x3 - x2)
    return y0 + f[:, 2] * (y1 - y0)


def rock(subdivisions: int, seed: int, squash: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unit, tris = icosphere(subdivisions)
    fbm = np.zeros(len(unit))
    for octave in range(5):
        fbm += value_noise(unit * (1.6 * 2.0 ** octave) + seed, seed + octave) * 0.5 ** octave
    radius = 1.0 + 0.22 * fbm
    positions = unit * radius[:, None] * np.array([1.0, squash, 1.0])
    uvs = np.stack([0.5 + np.arctan2(unit[:, 2], unit[:, 0]) / (2.0 * np.pi), 0.5 - np.arcsin(unit[:, 1]) / np.pi], 1)
    return positions, tris, uvs


def column(radial: int, rings: int, flutes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fluted shaft from y = 0 to y = 6 with a flared base and capital, capped at both ends."""
    theta = np.linspace(0.0, 2.0 * np.pi, radial, endpoint=False)
    y = np.linspace(0.0, 6.0, rings)
    flare = 0.12 * (np.exp(-y / 0.25) + np.exp((y - 6.0) / 0.25))
    flute = 0.03 * np.abs(np.sin(theta * flutes / 2.0))
    r = (0.42 + flare)[:, None] - flute[None, :]
    positions = np.stack([r * np.cos(theta)[None, :], np.repeat(y[:, None], radial, 1), r * np.sin(theta)[None, :]], -1)
    positions = positions.reshape(-1, 3)
    uvs = np.stack(np.meshgrid(theta / (2.0 * np.pi), y / 6.0), -1).reshape(-1, 2)
    i = np.arange(rings - 1)[:, None] * radial
    j = np.arange(radial)[None, :]
    a, b = (i + j).ravel(), (i + (j + 1) % radial).ravel()
    c, d = a + radial, b + radial
    # Counter-clockwise seen from outside: around the shaft, theta runs from +X towards +Z.
    side = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    caps = []
    for ring, flip in ((0, False), (rings - 1, True)):
        centre = len(positions)
        positions = np.concatenate([positions, [[0.0, y[ring], 0.0]]])
        uvs = np.concatenate([uvs, [[0.5, ring / (rings - 1)]]])
        k = ring * radial + np.arange(radial)
        k2 = ring * radial + (np.arange(radial) + 1) % radial
        fan = np.stack([np.full(radial, centre), k, k2], 1)
        caps.append(fan[:, [0, 2, 1]] if flip else fan)
    return positions, np.concatenate([side, *caps]), uvs


def bush(cards: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leaf cards scattered through a squashed half ball of radius 1 (a card may dip below it), each a quad."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(cards, 3))
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    centre *= rng.uniform(0.2, 1.0, size=(cards, 1)) ** (1.0 / 3.0)
    centre[:, 1] = np.abs(centre[:, 1]) * 0.8
    u = rng.normal(size=(cards, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(u, rng.normal(size=(cards, 3)))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    half = 0.16
    corners = np.stack([centre - u * half - v * half, centre + u * half - v * half,
                        centre + u * half + v * half, centre - u * half + v * half], 1)
    positions = corners.reshape(-1, 3)
    uvs = np.tile(np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]), (cards, 1))
    base = (np.arange(cards) * 4)[:, None]
    tris = np.concatenate([base + np.array([0, 1, 2]), base + np.array([0, 2, 3])])
    return positions, tris, uvs


def vertex_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = positions[tris]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normals = np.zeros_like(positions)
    for k in range(3):
        np.add.at(normals, tris[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 0.0, length, 1.0)


# --------------------------------------------------------------------------- glTF

# Meshes drawn with an alpha-scissor material.
ALPHA_TESTED = {"Bush"}
LEAF_TEXTURE_SIZE = 64
# The leaf tint in sRGB, as Godot shows it; glTF stores base colour factors linear.
LEAF_TINT = (0.30, 0.52, 0.20)
LEAF_ROUGHNESS = 0.6


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def leaf_rgba(size: int) -> np.ndarray:
    """A white leaf shape, opaque inside and transparent outside, as (size, size, 4) uint8 rows from the top."""
    v = np.arange(size, dtype=np.float64)[:, None] / (size - 1)
    u = np.arange(size, dtype=np.float64)[None, :] / (size - 1) * 2.0 - 1.0
    inside = (np.abs(u) <= np.sin(v * np.pi) * 0.8) & (v > 0.05) & (v < 0.95)
    rgba = np.full((size, size, 4), 255, dtype=np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0)
    return rgba


def write_png(rgba: np.ndarray, out: Path) -> None:
    """An 8-bit RGBA PNG, with the standard library alone."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width = rgba.shape[:2]
    rows = b"".join(b"\0" + rgba[y].tobytes() for y in range(height))  # filter type 0 on every row
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    out.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9))
                    + chunk(b"IEND", b""))


def write_glb(meshes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], out: Path) -> int:
    """Writes `out` and the leaf texture beside it (<stem>_leaf.png). Returns the triangle count."""
    blob = bytearray()
    buffer_views, accessors, gltf_meshes, nodes = [], [], [], []

    def add(array: np.ndarray, component: int, kind: str, target: int, bounds: bool = False) -> int:
        while len(blob) % 4:
            blob.append(0)
        buffer_views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes, "target": target})
        blob.extend(array.tobytes())
        accessor = {"bufferView": len(buffer_views) - 1, "componentType": component, "count": len(array), "type": kind}
        if bounds:
            accessor["min"] = array.min(axis=0).tolist()
            accessor["max"] = array.max(axis=0).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    triangles = 0
    for name, (positions, tris, uvs) in meshes.items():
        normals = vertex_normals(positions, tris)
        attributes = {
            "POSITION": add(positions.astype("<f4"), 5126, "VEC3", 34962, bounds=True),
            "NORMAL": add(normals.astype("<f4"), 5126, "VEC3", 34962),
            "TEXCOORD_0": add(uvs.astype("<f4"), 5126, "VEC2", 34962),
        }
        indices = add(tris.astype("<u4").ravel(), 5125, "SCALAR", 34963)
        primitive = {"attributes": attributes, "indices": indices, "mode": 4}
        if name in ALPHA_TESTED:
            primitive["material"] = 0
        gltf_meshes.append({"name": name, "primitives": [primitive]})
        nodes.append({"name": name, "mesh": len(gltf_meshes) - 1})
        triangles += len(tris)

    # Alpha-tested cards carry their whole material, as real foliage does: the import keeps them at full detail instead
    # of simplifying away their coverage, and the scene draws the bushes with it. The leaf is a PNG beside the .glb
    # rather than inside it, so its committed .import pins lossless compression with mipmaps; an embedded image would
    # be extracted with Godot's defaults, which the editor recompresses lossily once it shows the texture in 3D.
    leaf = out.with_name(f"{out.stem}_leaf.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_png(leaf_rgba(LEAF_TEXTURE_SIZE), leaf)
    materials = [{
        "name": "Leaves",
        "pbrMetallicRoughness": {
            "baseColorFactor": [*(srgb_to_linear(c) for c in LEAF_TINT), 1.0],
            "baseColorTexture": {"index": 0},
            "metallicFactor": 0.0,
            "roughnessFactor": LEAF_ROUGHNESS,
        },
        "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": True,
    }]
    gltf = {"asset": {"version": "2.0", "generator": "tools/make_meshlet_stress.py"}, "scene": 0, "materials": materials,
            "textures": [{"source": 0}], "images": [{"name": "Leaf", "uri": leaf.name}],
            "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": gltf_meshes,
            "accessors": accessors, "bufferViews": buffer_views, "buffers": [{"byteLength": len(blob)}]}
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    with out.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(header) + 8 + len(blob)))
        f.write(struct.pack("<II", len(header), 0x4E4F534A) + header)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    return triangles


def build_meshes() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The scene's meshes by node name, which 06_meshlet_stress.gd looks up."""
    return {
        "RockA": rock(6, seed=11, squash=0.7),
        "RockB": rock(6, seed=29, squash=0.85),
        "Boulder": rock(7, seed=47, squash=0.75),
        "Column": column(radial=256, rings=512, flutes=24),
        "Bush": bush(cards=2000, seed=5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"the .glb to write (default {DEFAULT_OUT})")
    args = parser.parse_args()
    meshes = build_meshes()
    triangles = write_glb(meshes, args.out)
    size_kib = args.out.stat().st_size // 1024
    print(f"wrote {args.out} ({len(meshes)} meshes, {triangles} triangles, {size_kib} KiB) and its leaf texture")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
