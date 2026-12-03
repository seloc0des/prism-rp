"""Track B visibility-buffer shaders on lavapipe: shared helpers, Hi-Z, meshlet culling, tile classification
and material shading. Expected values come from numpy, independently of the shaders' formulas."""

import struct

import numpy as np
import pytest

import track_b as tb
from harness import Buf, Dispatch, Img, groups_for

HELPERS = str(tb.HERE_SHADERS / "test_vis_helpers.comp.glsl")
MODE_PAYLOAD, MODE_CULL, MODE_BARYCENTRIC, MODE_NORMAL, MODE_HIZ, MODE_SAMPLES = range(6)

PROJ = tb.godot_projection(70.0, 16 / 9, 0.05, 100.0)
VIEW = tb.look_at_view((0.0, 1.0, 3.0), (0.0, 0.0, -2.0))
VIEW_PROJ = PROJ @ VIEW
EYE = np.array([0.0, 1.0, 3.0])


def f4(*v) -> bytes:
    return struct.pack("<4f", *(list(v) + [0.0] * (4 - len(v))))


def run_helpers(gpu, mode, cases, images=None, pre=(), hiz="hiz", hiz_mips=1):
    images = dict(images or {})
    images.setdefault(hiz, Img("r32f", data=np.zeros((1, 1))))
    out = gpu.run(
        images=images,
        buffers={"in": Buf(data=b"".join(cases)), "out": Buf(size=64 * len(cases))},
        dispatches=list(pre) + [Dispatch(HELPERS, {0: ("in", "storage_buffer"), 1: ("out", "storage_buffer"), 2: (hiz, "sampled_nearest")},
                                         pc=struct.pack("<4I", mode, len(cases), hiz_mips, 0), groups=((len(cases) + 63) // 64, 1, 1))],
        outputs=["out"],
    )
    return out["out"]


def hiz_dispatches(depth, hiz, w, h):
    sizes = [(w, h)]
    while max(sizes[-1]) > 1:
        sizes.append((max(1, sizes[-1][0] // 2), max(1, sizes[-1][1] // 2)))
    shader = "visibility/vis_hi_z_build.comp.glsl"
    ds = [Dispatch(shader, {0: (depth, "sampled_nearest"), 1: (hiz, "storage", 0)},
                   pc=struct.pack("<4i2I", w, h, w, h, 0, 0), groups=groups_for(w, h))]
    for level in range(1, len(sizes)):
        (sw, sh), (dw, dh) = sizes[level - 1], sizes[level]
        ds.append(Dispatch(shader, {0: (hiz, "sampled_nearest"), 1: (hiz, "storage", level)},
                           pc=struct.pack("<4i2I", sw, sh, dw, dh, 1, level - 1), groups=groups_for(dw, dh)))
    return ds, sizes


# --------------------------------------------------------------------------- shared helpers

def test_payload_round_trip_and_empty_sentinel(gpu):
    cases = [(0, 0, 0, 0),                       # packed to (0, 0) before: indistinguishable from "empty"
             (1, 2, 3, 1),
             (0xFFFFFFFE, 0xFFFFFF, 123, 1),     # largest instance / meshlet / primitive
             (7, 4096, 5, 0),                    # meshlet IDs past the old 12-bit limit
             (123456, 777777, 64, 0)]
    raw = run_helpers(gpu, MODE_PAYLOAD, [struct.pack("<4I", *c) + bytes(48) for c in cases])
    for i, (inst, meshlet, prim, alpha) in enumerate(cases):
        out = struct.unpack_from("<8I", raw, 64 * i)
        assert out[:2] == tb.payload(inst, meshlet, prim, bool(alpha))
        assert out[2] == 0, f"{cases[i]} reads as empty"
        assert out[3] == 1, "PRISM_VIS_PAYLOAD_EMPTY must read as empty"
        assert out[4:8] == (inst, meshlet, prim, alpha)


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_triangle_cull_keeps_godot_front_faces(gpu):
    """Front-facing (clockwise on screen) triangles must survive under Godot's Y-flipped projection, back faces
    must not, mirrored instances swap the two, two-sided keeps both."""
    rng = np.random.default_rng(1)
    cases, expected = [], []
    for i in range(240):
        m3 = random_rotation(rng) * rng.uniform(0.5, 2.0)
        if i % 3 == 1:
            m3 = m3 @ np.diag([-1.0, 1.0, 1.0])            # mirrored
        elif i % 3 == 2:
            m3 = m3 @ np.diag([1.0, rng.uniform(0.3, 3.0), 1.0])
        center = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-0.5, 1.5), rng.uniform(-6.0, -2.0)])
        local = rng.normal(size=(3, 3)) * 0.4
        world = [center + m3 @ p for p in local]
        clips = [tb.project(VIEW_PROJ, p) for p in world]
        if min(c[3] for c in clips) < 0.1:
            continue
        ndc = [c[:2] / c[3] for c in clips]
        # Godot's front face: clockwise winding, outward normal cross(p2 - p0, p1 - p0) in local space
        outward = np.linalg.inv(m3).T @ np.cross(local[2] - local[0], local[1] - local[0])
        front = np.dot(outward, EYE - world[0]) > 0
        mirrored = np.linalg.det(m3) < 0
        for two_sided in (False, True):
            cases.append(f4(*ndc[0], *ndc[1]) + f4(*ndc[2], float(two_sided), float(mirrored)) + bytes(32))
            expected.append((not two_sided) and (not front))
    degenerate = [np.array([0.1, 0.1]), np.array([0.2, 0.2]), np.array([0.3, 0.3])]
    cases.append(f4(*degenerate[0], *degenerate[1]) + f4(*degenerate[2], 1.0, 0.0) + bytes(32))
    expected.append(True)

    raw = run_helpers(gpu, MODE_CULL, cases)
    culled = [struct.unpack_from("<f", raw, 64 * i)[0] == 1.0 for i in range(len(cases))]
    assert culled == expected
    assert sum(expected) > 50 and len(expected) - sum(expected) > 50  # both outcomes exercised


SAMPLE_VIEWPORT = (64.0, 48.0)


def covers_a_pixel_centre(px, viewport) -> bool:
    """Whether any pixel centre of the viewport lies inside the triangle or on its edge (corners in pixels)."""
    lo = np.maximum(np.ceil(px.min(axis=0) - 0.5), 0).astype(int)
    hi = np.minimum(np.floor(px.max(axis=0) - 0.5), np.array(viewport) - 1).astype(int)
    for y in range(lo[1], hi[1] + 1):
        for x in range(lo[0], hi[0] + 1):
            c = np.array([x + 0.5, y + 0.5])
            e = [(px[(i + 1) % 3][0] - px[i][0]) * (c[1] - px[i][1]) - (px[(i + 1) % 3][1] - px[i][1]) * (c[0] - px[i][0])
                 for i in range(3)]
            if min(e) >= 0 or max(e) <= 0:
                return True
    return False


def run_sample_test(gpu, triangles_px):
    vp = np.array(SAMPLE_VIEWPORT)
    cases = []
    for px in triangles_px:
        ndc = px / vp * 2.0 - 1.0
        cases.append(f4(*ndc[0], *ndc[1]) + f4(*ndc[2]) + f4(*vp) + bytes(16))
    raw = run_helpers(gpu, MODE_SAMPLES, cases)
    return [struct.unpack_from("<f", raw, 64 * i)[0] == 1.0 for i in range(len(cases))]


def test_sample_cull_never_drops_a_triangle_that_covers_a_pixel_centre(gpu):
    """The mesh shader drops triangles that would make no fragment. It must never drop one that would, and should
    drop most of the sub-pixel ones dense meshes are made of at a distance."""
    rng = np.random.default_rng(7)
    triangles, covers = [], []
    for i in range(3000):
        size = (0.3, 0.8, 2.0, 6.0)[i % 4]
        centre = rng.uniform(-6.0, 70.0, size=2)
        px = centre + rng.normal(size=(3, 2)) * size
        if i % 50 == 0:
            px[0] = np.floor(px[0]) + 0.5  # a corner exactly on a pixel centre
        triangles.append(px)
        covers.append(covers_a_pixel_centre(px, SAMPLE_VIEWPORT))
    culled = run_sample_test(gpu, triangles)
    wrongly = [i for i in range(len(triangles)) if culled[i] and covers[i]]
    assert not wrongly, f"dropped triangles that cover a pixel centre: {[triangles[i].tolist() for i in wrongly[:3]]}"
    misses = [i for i in range(len(triangles)) if not covers[i]]
    assert len(misses) > 500
    assert sum(culled[i] for i in misses) > 0.5 * len(misses)


def test_sample_cull_cases(gpu):
    t = np.array
    cases = [
        (t([[10.6, 10.6], [11.4, 10.6], [11.0, 11.4]]), True),    # between four pixel centres
        (t([[-5.0, 3.0], [-1.0, 3.0], [-3.0, 9.0]]), True),       # left of the viewport
        (t([[30.0, 50.0], [40.0, 50.0], [35.0, 60.0]]), True),    # below it
        (t([[11.5, 11.5], [12.2, 11.6], [11.8, 12.3]]), False),   # a corner on a centre
        (t([[10.53, 10.0], [11.4, 10.0], [11.0, 11.0]]), False),  # 1/32 pixel short of a centre: snapping may reach it
        (t([[60.0, 40.0], [80.0, 40.0], [70.0, 60.0]]), False),   # partly on screen
    ]
    culled = run_sample_test(gpu, [px for px, _ in cases])
    assert culled == [expected for _, expected in cases]


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("side", ["min", "max"])
@pytest.mark.parametrize("gap, culled", [(1 / 64, False), (1 / 32, False), (1 / 16 - 1 / 512, False), (0.2, True)])
def test_sample_cull_margin(gpu, axis, side, gap, culled):
    """A box edge `gap` pixels short of the centre at 10.5: snapping can carry a corner up to just under 1/16 of a
    pixel, so anything closer must be kept. The other axis always holds a centre (20.5)."""
    if side == "min":   # the box starts just past the centre
        lo, hi = 10.5 + gap, 11.3
    else:               # the box ends just before it
        lo, hi = 9.7, 10.5 - gap
    px = np.array([[lo, 20.0], [hi, 20.0], [hi, 21.0]])
    if axis == 1:
        px = px[:, ::-1].copy()
    assert run_sample_test(gpu, [px]) == [culled]


def ray_bary(tri, ndc, inv_view_proj):
    """Barycentrics of the point on the triangle's plane seen through `ndc` (ray-plane intersection)."""
    a = inv_view_proj @ np.array([*ndc, 1.0, 1.0])
    b = inv_view_proj @ np.array([*ndc, 0.5, 1.0])
    a, b = a[:3] / a[3], b[:3] / b[3]
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    t = np.dot(tri[0] - a, n) / np.dot(b - a, n)
    q = a + t * (b - a)
    m = np.column_stack([tri[1] - tri[0], tri[2] - tri[0]])
    l12 = np.linalg.lstsq(m, q - tri[0], rcond=None)[0]
    return np.array([1 - l12.sum(), l12[0], l12[1]])


def test_barycentrics_exact_with_corners_behind_camera(gpu):
    rng = np.random.default_rng(2)
    width, height = 1920, 1080
    inv_vp = np.linalg.inv(VIEW_PROJ)
    cases, expect = [], []
    behind = 0
    while len(cases) < 120:
        # A visible point Q with known barycentrics, on a big triangle that may reach behind the camera
        q = EYE + (np.linalg.inv(VIEW[:3, :3]) @ np.array([rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), -1.0])) * rng.uniform(1.0, 6.0)
        lam = rng.dirichlet([1.0, 1.0, 1.0])
        v0, v1 = q + rng.normal(size=3) * 6.0, q + rng.normal(size=3) * 6.0
        v2 = (q - lam[0] * v0 - lam[1] * v1) / lam[2]
        tri = [v0, v1, v2]
        clips = [tb.project(VIEW_PROJ, p) for p in tri]
        if min(lam) < 0.05 or np.linalg.norm(v2 - q) > 60:
            continue
        behind += any(c[3] < 0 for c in clips)
        clip_q = tb.project(VIEW_PROJ, q)
        ndc = clip_q[:2] / clip_q[3]
        h = 0.01
        step = np.array([2.0 / width, 2.0 / height]) * h
        ddx = (ray_bary(tri, ndc + [step[0], 0], inv_vp) - ray_bary(tri, ndc - [step[0], 0], inv_vp)) / (2 * h)
        ddy = (ray_bary(tri, ndc + [0, step[1]], inv_vp) - ray_bary(tri, ndc - [0, step[1]], inv_vp)) / (2 * h)
        cases.append(f4(*clips[0]) + f4(*clips[1]) + f4(*clips[2]) + f4(*ndc, 1.0 / width, 1.0 / height))
        expect.append((lam, ddx, ddy))
    assert behind >= 20, "need triangles with corners behind the camera"

    raw = run_helpers(gpu, MODE_BARYCENTRIC, cases)
    out = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4, 4)
    for (lam, ddx, ddy), o in zip(expect, out):
        assert o[0, 3] == 1.0
        np.testing.assert_allclose(o[0, :3], lam, atol=2e-4)
        scale = max(np.abs(ddx).max(), np.abs(ddy).max(), 1e-6)
        np.testing.assert_allclose(o[1, :3], ddx, atol=2e-3 * scale + 1e-7)
        np.testing.assert_allclose(o[2, :3], ddy, atol=2e-3 * scale + 1e-7)


def test_barycentrics_report_edge_on_triangles(gpu):
    # The triangle's plane contains the eye: every pixel sees it edge-on.
    tri = [EYE + np.array([0.0, 0.0, -1.0]), EYE + np.array([0.0, 0.0, -3.0]), EYE + np.array([0.0, 1.0, -2.0])]
    clips = [tb.project(VIEW_PROJ, p) for p in tri]
    raw = run_helpers(gpu, MODE_BARYCENTRIC, [f4(*clips[0]) + f4(*clips[1]) + f4(*clips[2]) + f4(0.1, 0.2, 1 / 1920, 1 / 1080)])
    assert struct.unpack_from("<4f", raw, 0)[3] == 0.0


def test_normal_matrix_matches_inverse_transpose(gpu):
    rng = np.random.default_rng(3)
    cases, expected = [], []
    for i in range(64):
        m3 = rng.normal(size=(3, 3))
        if i % 2:
            m3 = m3 @ np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(m3) > 0 else m3
        n = rng.normal(size=3)
        cases.append(f4(*m3[:, 0]) + f4(*m3[:, 1]) + f4(*m3[:, 2]) + f4(*n))
        e = np.linalg.inv(m3).T @ n
        expected.append(e / np.linalg.norm(e))
    out = np.frombuffer(run_helpers(gpu, MODE_NORMAL, cases), dtype=np.float32).reshape(-1, 4, 4)
    np.testing.assert_allclose(out[:, 0, :3], np.array(expected), atol=1e-4)


# --------------------------------------------------------------------------- Hi-Z

def hiz_test_depth(rng, w, h):
    depth = np.full((h, w), 0.8) + rng.uniform(-0.05, 0.05, size=(h, w))   # a near wall...
    holes = rng.random((h, w)) < 0.01                                     # ...with far pixels poking through
    holes[:, -3:] |= rng.random((h, 3)) < 0.15                            # including the right and bottom edges
    holes[-3:, :] |= rng.random((3, w)) < 0.15
    depth[holes] = 0.1
    return depth.astype(np.float32)


@pytest.mark.parametrize("size", [(45, 27), (100, 61), (64, 64)])
def test_hiz_pyramid_covers_every_pixel(gpu, size):
    w, h = size
    depth = hiz_test_depth(np.random.default_rng(w * h), w, h)
    dispatches, sizes = hiz_dispatches("depth", "hiz", w, h)
    out = gpu.run(images={"depth": Img("r32f", data=depth), "hiz": Img("r32f", w, h, mips=len(sizes))},
                  dispatches=dispatches, outputs=["hiz"])["hiz"]
    for level, (lw, lh) in enumerate(sizes):
        got = out[level][..., 0]
        assert got.shape == (lh, lw)
        for ty in range(lh):
            y0, y1 = ty << level, (h if ty == lh - 1 else (ty + 1) << level)
            for tx in range(lw):
                x0, x1 = tx << level, (w if tx == lw - 1 else (tx + 1) << level)
                assert got[ty, tx] == depth[y0:y1, x0:x1].min(), (level, tx, ty)


def test_hiz_occlusion_is_conservative(gpu):
    w, h = 100, 61
    rng = np.random.default_rng(4)
    depth = hiz_test_depth(rng, w, h)
    dispatches, sizes = hiz_dispatches("depth", "hiz", w, h)

    rects, nearest = [], []
    for _ in range(3000):
        size_uv = rng.uniform(0.0, 0.4, size=2) ** 2 * 2
        lo = rng.uniform(0.0, 1.0, size=2)
        rects.append(np.concatenate([lo, np.minimum(lo + size_uv, 1.0)]).astype(np.float32))
        nearest.append(np.float32(rng.uniform(0.3, 0.75)))
    cases = [f4(*r) + f4(z) + bytes(32) for r, z in zip(rects, nearest)]
    raw = run_helpers(gpu, MODE_HIZ, cases, images={"depth": Img("r32f", data=depth), "hiz": Img("r32f", w, h, mips=len(sizes))},
                      pre=dispatches, hiz_mips=len(sizes))
    occluded = [struct.unpack_from("<f", raw, 64 * i)[0] == 1.0 for i in range(len(cases))]

    size0 = np.array([w, h], dtype=np.float32)
    truly_hidden = 0
    for r, z, occ in zip(rects, nearest, occluded):
        p_min = np.clip(np.floor(r[:2] * size0), 0, size0 - 1).astype(int)
        p_max = np.clip(np.floor(r[2:] * size0), 0, size0 - 1).astype(int)
        true_far = depth[p_min[1]:p_max[1] + 1, p_min[0]:p_max[0] + 1].min()
        if occ:
            assert z < true_far, f"rect {r} reported occluded but a pixel at depth {true_far} is behind {z}"
        truly_hidden += z < true_far
    # ...and it still culls. Far "holes" make big footprints unprovable (a level-4 footprint spans up to
    # 1024 pixels), so only part of the truly hidden rects can be culled; ~27% with this depth map.
    assert sum(occluded) > 200 and truly_hidden > sum(occluded)


# --------------------------------------------------------------------------- meshlet culling

CULL_VIEW = tb.look_at_view((0.0, 0.0, 5.0), (0.0, 0.0, 0.0))
CULL_VIEW_PROJ = tb.godot_projection(70.0, 1.0, 0.1, 100.0) @ CULL_VIEW


def cull_scene(instances):
    """instances: list of (world, flags, meshlet kwargs[, meshlet count]), one meshlet each unless a count is given.
    Instance i's meshlets have 10 + i triangles. Returns the meshlets, the instances and each instance's meshlet count."""
    meshlets, inst, counts = [], [], []
    for i, (world, flags, kw, *count) in enumerate(instances):
        n = count[0] if count else 1
        meshlets += [tb.gpu_meshlet(0, 0, 3, 10 + i, (0, 0, 0), 0.5, **kw)] * n
        inst.append(tb.gpu_instance(world, sum(counts), n, 0, 0, flags))
        counts.append(n)
    return b"".join(meshlets), b"".join(inst), counts


CULL_BINDINGS = {
    0: ("ubo", "uniform_buffer"), 1: ("meshlets", "storage_buffer"), 2: ("instances", "storage_buffer"),
    3: ("chunks", "storage_buffer"), 4: ("fn", "storage_buffer"), 5: ("visible", "storage_buffer"),
    6: ("draws", "storage_buffer"), 7: ("counters", "storage_buffer"), 8: ("tasks", "storage_buffer"),
    9: ("hiz", "sampled_nearest"), 10: ("lods", "storage_buffer")}


def cull_chunks(counts):
    """The host's phase 1 chunks for instances with these meshlet counts: (instance, first meshlet) per 64 meshlets."""
    return [(i, first) for i, n in enumerate(counts) for first in range(0, n, 64)]


def cull_dispatch(phase, chunk_count, meshlet_total):
    """As the host dispatches: phase 1 a workgroup per chunk in rows of 65,535, phase 2 for the meshlet total (its
    threads past the false-negative count exit)."""
    if phase == 0:
        groups = (min(chunk_count, 65_535), (chunk_count + 65_534) // 65_535, 1)
    else:
        groups = ((meshlet_total + 63) // 64, 1, 1)
    return Dispatch("visibility/vis_cull_meshlets.comp.glsl", CULL_BINDINGS, groups=groups)


def run_cull(gpu, instances, phase, hiz_depth, max_visible=16, max_fn=16, hiz=1, counters=(0, 0, 0), false_negatives=b"",
             pairs=False):
    """Returns the counters, each list's entries (instances, or (instance, meshlet) pairs with pairs=True), sorted, the
    mesh-task commands, the queued false negatives' instances and the raw queue."""
    meshlets, inst, counts = cull_scene(instances)
    chunks = cull_chunks(counts)
    lods = tb.gpu_meshlet_lod() * sum(counts)  # full detail, LOD off
    ubo = tb.cull_ubo(CULL_VIEW_PROJ, CULL_VIEW_PROJ, (0, 0, 5), 0.1, tb.frustum_planes(CULL_VIEW_PROJ), 0, len(chunks),
                      max_visible, max_fn, phase, (64, 64), hiz=hiz)
    dispatches, sizes = hiz_dispatches("depth", "hiz", 64, 64)
    ubo = ubo[:240] + struct.pack("<I", len(sizes)) + ubo[244:]
    out = gpu.run(
        images={"depth": Img("r32f", data=np.full((64, 64), hiz_depth)), "hiz": Img("r32f", 64, 64, mips=len(sizes))},
        buffers={"ubo": Buf(data=ubo), "meshlets": Buf(data=meshlets), "instances": Buf(data=inst),
                 "chunks": Buf(data=b"".join(tb.u32s(*c) for c in chunks)),
                 "fn": Buf(data=false_negatives, size=8 * max_fn), "visible": Buf(size=16 * max_visible),
                 "draws": Buf(size=32 * max_visible), "counters": Buf(data=tb.u32s(*counters, 0)),
                 "tasks": Buf(data=tb.u32s(0, 1, 1, 0, 1, 1)), "lods": Buf(data=lods)},
        dispatches=dispatches + [cull_dispatch(phase, len(chunks), sum(counts))],
        outputs=["fn", "visible", "draws", "counters", "tasks"])
    counters = struct.unpack("<3I", out["counters"][:12])
    lists = {}
    for name, list_index, count in (("opaque", 0, counters[0]), ("masked", 1, counters[2])):
        entries = []
        for slot in range(min(count, max_visible)):
            index = list_index * max_visible + slot
            vis = struct.unpack_from("<2I", out["visible"], 8 * index)
            draw = struct.unpack_from("<4I", out["draws"], 16 * index)
            assert draw == (3 * (10 + vis[0]), 1, 0, index)
            entries.append(vis if pairs else vis[0])
        lists[name] = sorted(entries)
    tasks = struct.unpack("<6I", out["tasks"])
    fn = [struct.unpack_from("<2I", out["fn"], 8 * i)[0] for i in range(min(counters[1], max_fn))]
    return counters, lists, tasks, sorted(fn), out["fn"]


def test_cull_frustum_cone_and_lists(gpu):
    away_cone = {"cone_apex": (0, 0, 0), "cone_axis": (0, 0, -1), "cone_cutoff": 0.5}   # every face points away from +Z
    instances = [
        (tb.translate(0, 0, 0), tb.FLAG_VISIBLE, {}),                                          # 0 visible
        (tb.translate(1, 0, 0), tb.FLAG_VISIBLE | tb.FLAG_ALPHA_TEST, {}),                     # 1 masked list
        (tb.translate(100, 0, 0), tb.FLAG_VISIBLE, {}),                                        # 2 outside the frustum
        (tb.translate(0, 0, 0), 0, {}),                                                        # 3 hidden instance
        (tb.translate(-1, 0, 0), tb.FLAG_VISIBLE, away_cone),                                  # 4 back-facing cluster
        (tb.translate(-1, 1, 0) @ tb.scale(2, 1, 1), tb.FLAG_VISIBLE, away_cone),              # 5 non-uniform scale: no cone test
        (tb.translate(-1, -1, 0), tb.FLAG_VISIBLE | tb.FLAG_TWO_SIDED, away_cone),             # 6 two-sided: no cone test
        (tb.translate(1, 1, 0) @ tb.scale(-1, 1, 1), tb.FLAG_VISIBLE, away_cone),              # 7 mirrored, still back-facing
    ]
    counters, lists, tasks, _, _ = run_cull(gpu, instances, 0, 0.0, hiz=0)
    assert lists == {"opaque": [0, 5, 6], "masked": [1]}
    assert counters == (3, 0, 1)
    assert tasks == (3, 1, 1, 1, 1, 1)


def test_cull_false_negative_overflow_draws_instead_of_dropping(gpu):
    instances = [(tb.translate(x, 0, 0), tb.FLAG_VISIBLE, {}) for x in (-1.5, -0.75, 0.0, 0.75, 1.5)]
    # Last frame's depth is the nearest possible everywhere: every meshlet tests as occluded in Phase 1.
    counters, lists, _, fn, fn_raw = run_cull(gpu, instances, 0, 1.0, max_fn=2)
    assert counters[1] == 5                       # all five rejected by Hi-Z
    assert len(fn) == 2                           # two fit the queue...
    assert sorted(fn + lists["opaque"]) == [0, 1, 2, 3, 4]   # ...and the other three are drawn, not lost

    # Phase 2 against an empty (far) depth buffer: the queued two come back.
    counters2, lists2, tasks2, _, _ = run_cull(gpu, instances, 1, 0.0, max_fn=2, counters=(0, 2, 0), false_negatives=fn_raw)
    assert lists2["opaque"] == fn
    assert tasks2[0] == 2


def test_cull_phase1_queues_everything_hidden(gpu):
    instances = [(tb.translate(x, 0, 0), tb.FLAG_VISIBLE, {}) for x in (-1.0, 0.0, 1.0)]
    counters, lists, tasks, fn, _ = run_cull(gpu, instances, 0, 1.0)
    assert fn == [0, 1, 2] and lists["opaque"] == [] and tasks[0] == 0
    counters, lists, _, fn, _ = run_cull(gpu, instances, 0, 0.0)   # nothing in front: all visible
    assert lists["opaque"] == [0, 1, 2] and fn == []


@pytest.mark.parametrize("visible", [64, 197, 65_600])
def test_cull_mesh_task_command_stays_within_vulkan_guaranteed_limits(gpu, visible):
    # Vulkan guarantees 65,535 mesh workgroups along each axis and 4,194,304 in total; lavapipe allows 65,536 along X.
    # A meshlet an instance, a chunk each: 65,600 chunks take the first phase's dispatch to a second row.
    instances = [(tb.translate(0, 0, 0), tb.FLAG_VISIBLE, {})] * visible
    counters, lists, tasks, _, _ = run_cull(gpu, instances, 0, 0.0, max_visible=visible, hiz=0)
    assert counters[0] == visible and lists["opaque"] == list(range(visible))
    x, y, z = tasks[:3]
    assert x <= 65_535 and y <= 65_535 and z == 1 and x * y <= 4_194_304
    assert visible <= x * y < visible + x   # one workgroup per meshlet, the last row's spares fewer than a row


def test_cull_draws_every_meshlet_of_instances_spanning_chunks(gpu):
    counts = [1, 64, 65, 130]
    instances = [(tb.translate(0, 0, 0), tb.FLAG_VISIBLE, {}, n) for n in counts]
    counters, lists, _, _, _ = run_cull(gpu, instances, 0, 0.0, max_visible=sum(counts), hiz=0, pairs=True)
    assert counters == (sum(counts), 0, 0)
    assert lists["opaque"] == [(i, m) for i, n in enumerate(counts) for m in range(n)]


# --------------------------------------------------------------------------- tile classification

def classify(gpu, vis, instances_materials, max_items, count=False):
    h, w = vis.shape[:2]
    inst = b"".join(tb.gpu_instance(np.eye(4), 0, 1, 0, m, tb.FLAG_VISIBLE) for m in instances_materials)
    ubo = tb.shade_ubo(VIEW_PROJ, VIEW, w, h, max_items, flags=tb.SHADE_COUNT if count else 0)
    out = gpu.run(
        images={"vis": Img("rg32ui", data=vis)},
        buffers={"ubo": Buf(data=ubo), "instances": Buf(data=inst), "items": Buf(size=8 * max_items),
                 "dispatch": Buf(data=tb.u32s(256, 0, 1, 0)), "counters": Buf(size=16)},
        dispatches=[Dispatch("visibility/vis_tile_classify.comp.glsl", {
            0: ("ubo", "uniform_buffer"), 1: ("vis", "sampled_nearest"), 2: ("instances", "storage_buffer"),
            3: ("items", "storage_buffer"), 4: ("dispatch", "storage_buffer"), 5: ("counters", "storage_buffer")},
            groups=groups_for(w, h))],
        outputs=["items", "dispatch", "counters"])
    dispatch = struct.unpack("<4I", out["dispatch"])
    items = [struct.unpack_from("<2I", out["items"], 8 * i) for i in range(min(dispatch[3], max_items))]
    return dispatch, items, struct.unpack("<4I", out["counters"])


def test_classify_bins_materials_and_sizes_the_2d_dispatch(gpu):
    vis = np.full((12, 20, 2), tb.EMPTY, dtype=np.uint64)
    vis[1, 1] = tb.payload(0, 0, 0)     # (0, 0): the old "background" value, a real pixel now
    vis[2, 2] = tb.payload(1, 5, 7)
    vis[1, 9] = tb.payload(2, 0, 1)     # material 300 -> last bin
    vis[1, 10] = tb.payload(3, 0, 1)    # material 255 -> same bin
    vis[9, 17] = tb.payload(1, 0, 2)
    materials = [0, 3, 300, 255]
    dispatch, items, counters = classify(gpu, vis, materials, max_items=64)
    tiles = {}
    for packed, bin_ in items:
        tiles.setdefault((packed & 0xFFFF, packed >> 16), set()).add(bin_)
    assert tiles == {(0, 0): {0, 3}, (1, 0): {255}, (2, 1): {3}}
    assert dispatch == (256, 1, 1, 4)
    assert counters == (0, 0, 0, 0)                                  # counting is off

    dispatch, items, _ = classify(gpu, vis, materials, max_items=2)  # more work than room
    assert dispatch == (256, 1, 1, 4)                               # count is honest, rows cover what's stored
    assert len(items) == 2


def test_classify_counts_covered_pixels_when_asked(gpu):
    vis = np.full((12, 20, 2), tb.EMPTY, dtype=np.uint64)
    vis[3:7, 2:15] = tb.payload(0, 0, 0)
    _, _, counters = classify(gpu, vis, [0], max_items=64, count=True)
    assert counters[tb.COUNTER_COVERED] == 4 * 13


# --------------------------------------------------------------------------- normal_roughness resolve and shading

def quad(x0, x1, y0, y1, z, clockwise=True, normal=(0, 0, 1)):
    """Quad facing +Z; clockwise = Godot front face as seen from +Z. UV (0,0) at top-left."""
    pos = [(x0, y1, z), (x1, y1, z), (x1, y0, z), (x0, y0, z)]
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
    tris = [(0, 1, 2), (0, 2, 3)] if clockwise else [(0, 2, 1), (0, 3, 2)]
    return pos, uvs, tris, normal


def jitter_matrix(x, y):
    """Projection::add_jitter_offset on an identity correction, applied after the projection."""
    m = np.eye(4)
    m[0, 3], m[1, 3] = x, y
    return m


def quad_scene(quads, materials, view_proj, w, h, flags=None, prev_worlds=None):
    """Instance qi draws quad qi (one meshlet of two triangles) with material qi, at the identity transform. The
    visibility buffer is rasterized in numpy (pixel centres inside a triangle's projection); `pixels` maps each covered
    pixel to (quad, its world point, its UV)."""
    flags = flags or [tb.FLAG_VISIBLE] * len(quads)
    prev_worlds = prev_worlds or [None] * len(quads)
    positions, attrs, meshlet_verts, tris_packed, meshlets, instances = b"", b"", b"", b"", b"", b""
    world_tris = []
    for qi, (pos, uvs, tris, normal) in enumerate(quads):
        positions += b"".join(struct.pack("<4f", *p, 1.0) for p in pos)
        attrs += b"".join(tb.gpu_vertex_attributes(normal, (1, 0, 0, 1), uv) for uv in uvs)
        meshlet_verts += tb.u32s(0, 1, 2, 3)
        tris_packed += tb.pack_triangles(tris)
        meshlets += tb.gpu_meshlet(4 * qi, 2 * qi, 4, 2, (0, 0, 0), 2.0)
        instances += tb.gpu_instance(np.eye(4), qi, 1, 4 * qi, qi, flags[qi], prev_world=prev_worlds[qi])
        world_tris += [(qi, t, [np.array(pos[k], float) for k in tris[t]], [np.array(uvs[k], float) for k in tris[t]])
                       for t in range(2)]

    vis = np.full((h, w, 2), tb.EMPTY, dtype=np.uint64)
    pixels = {}
    inv_vp = np.linalg.inv(view_proj)
    for y in range(h):
        for x in range(w):
            p = np.array([(x + 0.5) / w * 2 - 1, (y + 0.5) / h * 2 - 1])
            for qi, t, corners, uvs in world_tris:
                c = [tb.project(view_proj, v) for v in corners]
                n = [ci[:2] / ci[3] for ci in c]
                e = [(n[(k + 1) % 3][0] - n[k][0]) * (p[1] - n[k][1]) - (n[(k + 1) % 3][1] - n[k][1]) * (p[0] - n[k][0])
                     for k in range(3)]
                if all(v >= 0 for v in e) or all(v <= 0 for v in e):
                    vis[y, x] = tb.payload(qi, 0, t)
                    b = ray_bary(corners, p, inv_vp)
                    pixels[(x, y)] = (qi, b @ np.array(corners), b @ np.array(uvs))
                    break
    buffers = {"meshlets": Buf(data=meshlets), "instances": Buf(data=instances), "positions": Buf(data=positions),
               "attrs": Buf(data=attrs), "mverts": Buf(data=meshlet_verts), "mtris": Buf(data=tris_packed),
               "materials": Buf(data=b"".join(materials))}
    return buffers, vis, pixels


def run_on_work_items(gpu, shader, buffers, vis, ubo, textures, images, pass_bindings, outputs, max_items=64):
    """vis_tile_classify, then `shader` on its work items with vis_surface.glsl's bindings plus `pass_bindings`."""
    h, w = vis.shape[:2]
    bufs = dict(buffers, ubo=Buf(data=ubo), items=Buf(size=8 * max_items), dispatch=Buf(data=tb.u32s(256, 0, 1, 0)),
                counters=Buf(size=16))
    surface = {0: ("ubo", "uniform_buffer"), 1: ("vis", "sampled_nearest"), 2: ("meshlets", "storage_buffer"),
               3: ("instances", "storage_buffer"), 4: ("positions", "storage_buffer"), 5: ("attrs", "storage_buffer"),
               6: ("mverts", "storage_buffer"), 7: ("mtris", "storage_buffer"), 8: ("materials", "storage_buffer"),
               9: (list(textures), "sampled_nearest"), 10: ("items", "storage_buffer"), 11: ("dispatch", "storage_buffer")}
    return gpu.run(images=dict(images, vis=Img("rg32ui", data=vis)), buffers=bufs, outputs=outputs, dispatches=[
        Dispatch("visibility/vis_tile_classify.comp.glsl", {0: ("ubo", "uniform_buffer"), 1: ("vis", "sampled_nearest"),
                 2: ("instances", "storage_buffer"), 3: ("items", "storage_buffer"), 4: ("dispatch", "storage_buffer"),
                 5: ("counters", "storage_buffer")}, groups=groups_for(w, h)),
        Dispatch(shader, {**surface, **pass_bindings}, indirect=("dispatch", 0))])


def test_resolve_writes_godots_normal_roughness(gpu):
    w = h = 32
    eye = (0.6, 0.4, 3.0)
    view = tb.look_at_view(eye, (0, 0, 0))
    view_proj = tb.godot_projection(70.0, 1.0, 0.1, 50.0) @ view
    quads = [quad(-1.8, -0.7, -0.5, 0.5, 0.0),                                       # 0: flat, static
             quad(-0.5, 0.5, -0.5, 0.5, 0.0),                                        # 1: normal-mapped, moved
             quad(0.7, 1.8, -0.5, 0.5, 0.0, clockwise=False, normal=(0, 0, -1))]     # 2: back face, double-sided
    materials = [tb.gpu_material(roughness=0.3),
                 tb.gpu_material(roughness=0.6, normal_scale=0.5, tex=(tb.INVALID_TEX, 0, tb.INVALID_TEX, tb.INVALID_TEX)),
                 tb.gpu_material(roughness=1.0, flags=1)]
    flags = [tb.FLAG_VISIBLE, tb.FLAG_VISIBLE | tb.FLAG_DYNAMIC, tb.FLAG_VISIBLE]
    buffers, vis, pixels = quad_scene(quads, materials, view_proj, w, h, flags=flags)

    fit = 191 / 255                       # a constant best-fit scale, so the scale's use shows
    before = np.full((h, w, 4), 51 / 255)
    out = run_on_work_items(
        gpu, "visibility/vis_resolve_normal_roughness.comp.glsl", buffers, vis,
        tb.shade_ubo(view_proj, view, w, h, 64, camera_pos=eye, flags=tb.SHADE_COUNT),
        ["normal_map"], {"normal_map": Img("rgba8", data=np.array([[[0.8, 0.5, 1.0, 1.0]]])),
                         "normal_roughness": Img("rgba8", data=before), "best_fit": Img("r8", data=np.full((1, 1), fit))},
        {12: ("normal_roughness", "storage"), 13: ("best_fit", "sampled_nearest"), 14: ("counters", "storage_buffer")},
        ["normal_roughness", "counters"])

    # Godot's normal map: XY from the texture (0.6, 0), Z rebuilt (0.8), the tangent frame T = +X, B = N x T = +Y,
    # blended halfway with the normal.
    mapped = np.array([0.0, 0.0, 1.0]) * 0.5 + np.array([0.6, 0.0, 0.8]) * 0.5
    world_normals = {0: np.array([0.0, 0.0, 1.0]), 1: mapped / np.linalg.norm(mapped), 2: np.array([0.0, 0.0, 1.0])}
    roughness = {0: 0.3 * 127 / 255, 1: 1.0 - 0.6 * 127 / 255, 2: 127 / 255}
    nr = out["normal_roughness"]
    seen = {0: 0, 1: 0, 2: 0}
    for y in range(h):
        for x in range(w):
            if (x, y) not in pixels:
                np.testing.assert_allclose(nr[y, x], before[y, x], atol=1e-6, err_msg=f"background {x},{y} was written")
                continue
            qi = pixels[(x, y)][0]
            seen[qi] += 1
            n = view[:3, :3] @ world_normals[qi]
            n /= np.linalg.norm(n)
            expected = np.append(n / np.abs(n).max() * fit * 0.5 + 0.5, roughness[qi])
            np.testing.assert_allclose(nr[y, x], expected, atol=1.01 / 255, err_msg=f"quad {qi} pixel {x},{y}")
    assert min(seen.values()) > 20
    counters = struct.unpack("<4I", out["counters"])
    assert counters[tb.COUNTER_COVERED] == counters[tb.COUNTER_RESOLVED] == len(pixels)


def godot_sun(n, v, l, albedo, roughness, metallic, light_color, specular_amount):
    """Godot's light_compute for DIFFUSE_BURLEY and SPECULAR_SCHLICK_GGX (scene_forward_lights_inc.glsl), without
    shadows: (diffuse light, specular light)."""
    def schlick(u):
        return (1.0 - u) ** 5
    ndl, ndv = max(n @ l, 0.0), max(n @ v, 1e-4)
    hv = (v + l) / np.linalg.norm(v + l)
    ldh, ndh = np.clip(l @ hv, 0, 1), np.clip(n @ hv, 0, 1)
    fd90 = 2.0 * ldh * ldh * roughness - 0.5
    diffuse = light_color * (1 / np.pi) * (1 + fd90 * schlick(ndv)) * (1 + fd90 * schlick(ndl)) * ndl
    alpha = roughness * roughness
    k = alpha / (1.0 - ndh * ndh + (ndh * alpha) ** 2)
    d = k * k / np.pi
    g = 0.5 / (2 * ndl * ndv * (1 - alpha) + (ndl + ndv) * alpha)
    f0 = 0.04 * (1 - metallic) + albedo * metallic
    f90 = np.clip(f0 @ np.full(3, 50 * 0.33), metallic, 1.0)
    f = f0 + (f90 - f0) * schlick(ldh)
    return diffuse, ndl * d * f * g * light_color * specular_amount


def shade(gpu, buffers, vis, ubo, textures, images, outputs, color_before=None, velocity_before=None):
    h, w = vis.shape[:2]
    images = dict(images)
    images["color"] = Img("rgba16f", data=np.zeros((h, w, 4)) if color_before is None else color_before)
    images["velocity"] = Img("rg16f", data=np.zeros((h, w, 2)) if velocity_before is None else velocity_before)
    images.setdefault("fog", Img("rgba16f", data=np.zeros((1, 1, 1, 4)), layers=1, volume=True))
    return run_on_work_items(gpu, "visibility/vis_shade_materials.comp.glsl", buffers, vis, ubo, textures, images,
                             {12: ("color", "storage"), 13: ("velocity", "storage"), 14: ("counters", "storage_buffer"),
                              15: ("fog", "sampled_linear")}, outputs)


def test_shade_materials_end_to_end(gpu):
    w = h = 32
    eye = np.array([0.0, 0.0, 3.0])
    view = tb.look_at_view(eye, (0, 0, 0))
    proj = tb.godot_projection(70.0, 1.0, 0.1, 50.0)
    jitter = (0.01, -0.02, -0.005, 0.015)
    view_proj = jitter_matrix(*jitter[:2]) @ proj @ view
    prev_view_proj = jitter_matrix(*jitter[2:]) @ proj @ view
    quads = [quad(-1.8, -0.7, -0.5, 0.5, 0.0),                                       # 0: unshaded, checker texture
             quad(-0.5, 0.5, -0.5, 0.5, 0.0),                                        # 1: shaded, moved since last frame
             quad(0.7, 1.8, -0.5, 0.5, 0.0, clockwise=False, normal=(0, 0, -1))]     # 2: back face, double-sided
    albedo = {1: np.array([0.5, 0.5, 0.5]), 2: np.array([0.2, 0.6, 0.4])}
    surface = {1: (0.5, 0.2), 2: (0.8, 0.0)}   # roughness, metallic
    materials = [tb.gpu_material(tex=(0, tb.INVALID_TEX, tb.INVALID_TEX, tb.INVALID_TEX), flags=4),
                 tb.gpu_material(base_color=(*albedo[1], 1), roughness=0.5, metallic=0.2, emissive=(0.05, 0.0, 0.0)),
                 tb.gpu_material(base_color=(*albedo[2], 1), roughness=0.8, flags=1)]
    moved = tb.translate(0.05, 0.02, 0.0)
    buffers, vis, pixels = quad_scene(quads, materials, view_proj, w, h, prev_worlds=[None, moved, None])

    sun_dir = np.array([0.3, 0.4, 0.866]) / np.linalg.norm([0.3, 0.4, 0.866])
    sun_color, sun_energy, specular = np.array([1.0, 0.9, 0.8]), 2.0, 0.5
    ambient = np.array([0.1, 0.1, 0.15])
    ubo = tb.shade_ubo(view_proj, view, w, h, 64, prev_view_proj=prev_view_proj, camera_pos=eye, jitter=jitter,
                       sun_dir=sun_dir, sun_energy=sun_energy, sun_color=sun_color, sun_specular=specular, ambient=ambient,
                       flags=tb.SHADE_SUN | tb.SHADE_MOTION_VECTORS | tb.SHADE_COUNT)
    checker = np.array([[[1, 0, 0, 1], [0, 1, 0, 1]], [[0, 0, 1, 1], [1, 1, 1, 1]]], float)
    color_before = np.full((h, w, 4), [0.25, 0.5, 0.75, 0.125])
    velocity_before = np.full((h, w, 2), -1.0)
    out = shade(gpu, buffers, vis, ubo, ["albedo"], {"albedo": Img("rgba8", data=checker)},
                ["color", "velocity", "counters"], color_before, velocity_before)

    def ndc(clip):
        return clip[:2] / clip[3]

    seen = {0: 0, 1: 0, 2: 0}
    for y in range(h):
        for x in range(w):
            if (x, y) not in pixels:
                np.testing.assert_allclose(out["color"][y, x], color_before[y, x], atol=1e-3, err_msg=f"background {x},{y}")
                np.testing.assert_allclose(out["velocity"][y, x], velocity_before[y, x], atol=1e-3)
                continue
            qi, point, uv = pixels[(x, y)]
            seen[qi] += 1
            prev_point = (moved @ np.append(point, 1.0))[:3] if qi == 1 else point
            velocity = ((ndc(tb.project(prev_view_proj, prev_point)) - jitter[2:]) - (ndc(tb.project(view_proj, point)) - jitter[:2])) * 0.5
            np.testing.assert_allclose(out["velocity"][y, x], velocity, atol=2e-4, err_msg=f"velocity quad {qi} pixel {x},{y}")
            assert out["color"][y, x, 3] == 0.0                     # alpha for subsurface scattering
            if qi == 0:
                if np.any(np.abs(uv - 0.5) < 0.03):
                    continue  # checker edge: nearest-texel choice is a coin toss
                texel = checker[int(uv[1] * 2), int(uv[0] * 2)]
                np.testing.assert_allclose(out["color"][y, x, :3], texel[:3], atol=2e-3, err_msg=f"pixel {x},{y} uv {uv}")
                continue
            roughness, metallic = surface[qi]
            v = (eye - point) / np.linalg.norm(eye - point)
            diffuse, spec = godot_sun(np.array([0.0, 0.0, 1.0]), v, sun_dir, albedo[qi], roughness, metallic,
                                      sun_color * sun_energy, specular)
            emission = np.array([0.05, 0.0, 0.0]) if qi == 1 else np.zeros(3)
            expected = emission + (ambient * albedo[qi] + diffuse * albedo[qi]) * (1 - metallic) + spec
            np.testing.assert_allclose(out["color"][y, x, :3], expected, rtol=3e-3, atol=1e-3, err_msg=f"quad {qi} pixel {x},{y}")
    assert min(seen.values()) > 20
    assert np.abs(out["velocity"][[y for (x, y), p in pixels.items() if p[0] == 1], [x for (x, y), p in pixels.items() if p[0] == 1]]).max() > 0.01
    counters = struct.unpack("<4I", out["counters"])
    assert counters[tb.COUNTER_COVERED] == counters[tb.COUNTER_SHADED] == len(pixels)


@pytest.mark.parametrize("mode", ["exponential", "exponential_legacy", "depth"])
def test_shade_applies_forward_plus_fog(gpu, mode):
    w = h = 32
    eye = np.array([0.0, 0.5, 3.0])
    view = tb.look_at_view(eye, (0, 0, 0))
    view_proj = tb.godot_projection(70.0, 1.0, 0.1, 50.0) @ view
    quads = [quad(-1.5, 0.0, -1.0, 1.0, 0.0), quad(0.0, 1.5, -1.0, 1.0, -3.0)]   # two depths
    albedo = np.array([0.8, 0.4, 0.2])
    materials = [tb.gpu_material(base_color=(*albedo, 1))] * 2
    buffers, vis, pixels = quad_scene(quads, materials, view_proj, w, h)
    ambient = np.array([0.5, 0.5, 0.5])
    fog_color = np.array([0.6, 0.7, 0.8])

    kwargs = {"camera_pos": eye, "ambient": ambient, "fog_color": fog_color}
    flags = tb.SHADE_FOG
    images = {}
    if mode == "depth":
        flags |= tb.SHADE_DEPTH_FOG
        kwargs.update(fog_density=0.9, fog_depth=(1.0, 6.0), fog_depth_curve=2.0)
    else:
        flags |= tb.SHADE_VOLUMETRIC_FOG | (tb.SHADE_FOG_LEGACY_BLENDING if mode == "exponential_legacy" else 0)
        kwargs.update(fog_density=0.15, fog_height=0.0, fog_height_density=0.3, volumetric=(0.1, 0.8))
        # Linear in z between the slice centres, so trilinear filtering returns the line itself.
        slices = 8
        z = (np.arange(slices) + 0.5) / slices
        froxels = np.stack([0.2 * z, 0.1 * z, 0 * z, 1 - 0.4 * z], axis=-1).reshape(slices, 1, 1, 4)
        images["fog"] = Img("rgba16f", data=froxels, layers=slices, volume=True)
    ubo = tb.shade_ubo(view_proj, view, w, h, 64, flags=flags, **kwargs)
    out = shade(gpu, buffers, vis, ubo, ["white"], dict(images, white=Img("rgba8", data=np.ones((1, 1, 4)))), ["color"])

    for (x, y), (qi, point, _) in pixels.items():
        dist = np.linalg.norm(point - eye)
        if mode == "depth":
            t = np.clip((dist - 1.0) / 5.0, 0, 1)
            amount = (t * t * (3 - 2 * t)) ** 2.0 * 0.9
        else:
            amount = 1 - np.exp(min(0.0, -dist * 0.15))
            amount = max(1 - np.exp(min(0.0, (point[1] - 0.0) * 0.3)), amount)
        fog_rgb, transmittance = fog_color * amount, 1 - amount
        if mode != "depth":
            view_depth = -(view @ np.append(point, 1.0))[2]
            fz = (view_depth * 0.1) ** 0.8
            vol_rgb, vol_a = np.array([0.2 * fz, 0.1 * fz, 0.0]), 1 - 0.4 * fz
            if mode == "exponential_legacy":
                fog_rgb, transmittance = vol_rgb + (fog_rgb - vol_rgb) * vol_a, transmittance * vol_a
            else:
                fog_rgb, transmittance = fog_rgb * vol_a + vol_rgb, transmittance * vol_a
        expected = ambient * albedo * transmittance + fog_rgb
        np.testing.assert_allclose(out["color"][y, x, :3], expected, rtol=3e-3, atol=1e-3, err_msg=f"quad {qi} pixel {x},{y}")


# --------------------------------------------------------------------------- cluster LOD selection

# A chain of four levels, full detail first: level k's parent is level k + 1, and the last has no parent. Errors and
# spheres grow toward the root, as the builder makes them. Every meshlet sits at the origin, inside the view.
LOD_CHAIN = [((0.0, 0.0, 0.0), 0.5 + 0.1 * k, 0.0 if k == 0 else 0.002 * 4 ** k) for k in range(4)]
LOD_NEAR = 0.1


def lod_chain_records():
    records = []
    for k, (center, radius, error) in enumerate(LOD_CHAIN):
        parent = LOD_CHAIN[k + 1] if k + 1 < len(LOD_CHAIN) else ((0.0, 0.0, 0.0), 0.0, tb.FLT_MAX)
        records.append(tb.gpu_meshlet_lod(center, radius, error, parent[0], parent[1], parent[2], depth=k))
    return b"".join(records)


def run_lod_cull(gpu, worlds, lod_mode, lod_scale):
    """Culls every level of the chain for each instance transform, with Hi-Z off. Returns, per instance, the levels
    drawn."""
    count = len(worlds) * len(LOD_CHAIN)
    meshlets = b"".join(tb.gpu_meshlet(0, 0, 3, 10 + k, (0, 0, 0), 0.5) for k in range(len(LOD_CHAIN)))
    inst = b"".join(tb.gpu_instance(world, 0, len(LOD_CHAIN), 0, 0, tb.FLAG_VISIBLE) for world in worlds)
    chunks = cull_chunks([len(LOD_CHAIN)] * len(worlds))
    ubo = tb.cull_ubo(CULL_VIEW_PROJ, CULL_VIEW_PROJ, (0, 0, 5), LOD_NEAR, tb.frustum_planes(CULL_VIEW_PROJ), 1, len(chunks),
                      count, count, 0, (64, 64), hiz=0, lod_mode=lod_mode, lod_scale=lod_scale)
    out = gpu.run(
        images={"hiz": Img("r32f", data=np.zeros((1, 1)))},
        buffers={"ubo": Buf(data=ubo), "meshlets": Buf(data=meshlets), "instances": Buf(data=inst),
                 "chunks": Buf(data=b"".join(tb.u32s(*c) for c in chunks)),
                 "fn": Buf(size=8 * count), "visible": Buf(size=16 * count), "draws": Buf(size=32 * count),
                 "counters": Buf(data=tb.u32s(0, 0, 0, 0)), "tasks": Buf(data=tb.u32s(0, 1, 1, 0, 1, 1)),
                 "lods": Buf(data=lod_chain_records())},
        dispatches=[cull_dispatch(0, len(chunks), count)],
        outputs=["visible", "counters"])
    drawn = [[] for _ in worlds]
    for slot in range(struct.unpack("<I", out["counters"][:4])[0]):
        instance_id, level = struct.unpack_from("<2I", out["visible"], 8 * slot)
        drawn[instance_id].append(level)
    return [sorted(levels) for levels in drawn]


def expected_level(world, lod_mode, lod_scale):
    """The level the reference picks, or None when a level's error lands within float error of the threshold."""
    picked = []
    for k, (center, radius, error) in enumerate(LOD_CHAIN):
        parent = LOD_CHAIN[k + 1] if k + 1 < len(LOD_CHAIN) else ((0, 0, 0), 0.0, tb.FLT_MAX)
        own = tb.lod_projected_error(center, radius, error, world, (0, 0, 5), LOD_NEAR, lod_mode, lod_scale)
        up = tb.lod_projected_error(parent[0], parent[1], parent[2], world, (0, 0, 5), LOD_NEAR, lod_mode, lod_scale)
        if min(abs(own - 1.0), abs(up - 1.0)) < 1e-4:
            return None
        if own <= 1.0 < up:
            picked.append(k)
    assert len(picked) == 1
    return picked[0]


def placed(distance, scale):
    world = np.diag([*scale, 1.0])
    world[2, 3] = 5.0 - distance  # on the camera's axis, `distance` in front of it
    return world


def test_lod_draws_exactly_one_level_per_chain_and_coarser_with_distance(gpu):
    # Dense enough that every level change lands between two neighbouring distances many times over, so a threshold
    # that's off by a few percent leaves some chain with no level or two.
    distances = list(np.geomspace(0.15, 90.0, 200))
    worlds = [placed(d, s) for s in ((1, 1, 1), (2, 2, 2), (1, 3, 1)) for d in distances]
    drawn = run_lod_cull(gpu, worlds, tb.LOD_PERSPECTIVE, 400.0)
    for world, levels in zip(worlds, drawn):
        expected = expected_level(world, tb.LOD_PERSPECTIVE, 400.0)
        assert len(levels) == 1, f"drew levels {levels} at {world[2, 3]}"
        if expected is not None:
            assert levels == [expected]
    unit = [levels[0] for levels in drawn[:len(distances)]]
    assert unit == sorted(unit) and unit[0] == 0 and unit[-1] == len(LOD_CHAIN) - 1  # all levels, coarser further out
    # A larger instance draws finer at the same distance, and non-uniform scale goes by its largest axis: (1, 3, 1)
    # draws as fine as uniform 3 would, so at least as fine as uniform 2.
    unit, double, stretched = drawn[:len(distances)], drawn[len(distances):2 * len(distances)], drawn[2 * len(distances):]
    assert all(big <= small for big, small in zip(double, unit))
    assert all(tall <= big for tall, big in zip(stretched, double))


def test_lod_orthographic_ignores_distance(gpu):
    worlds = [placed(d, (1, 1, 1)) for d in (0.3, 5.0, 60.0)]
    for scale in (100.0, 2000.0):
        drawn = run_lod_cull(gpu, worlds, tb.LOD_ORTHOGRAPHIC, scale)
        expected = expected_level(worlds[0], tb.LOD_ORTHOGRAPHIC, scale)
        assert drawn == [[expected]] * len(worlds)


def test_lod_off_draws_full_detail_only(gpu):
    worlds = [placed(d, (1, 1, 1)) for d in (0.3, 5.0, 60.0)]
    assert run_lod_cull(gpu, worlds, tb.LOD_OFF, 400.0) == [[0]] * len(worlds)
