// Standalone tests for prism::meshlet::build_cluster_lod (no Godot). Built and run by tests/unit/test_cluster_lod.py.

#include "prism_rp/meshlet/cluster_lod_builder.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace prism::meshlet;

static int g_failures = 0;
#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

struct Mesh {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<float> uv2s;
    std::vector<uint32_t> indices;  // clockwise seen from outside: Godot's front faces

    LodInput input() const {
        LodInput in;
        in.positions = positions.data();
        in.vertex_count = positions.size() / 3;
        in.normals = normals.empty() ? nullptr : normals.data();
        in.uvs = uvs.empty() ? nullptr : uvs.data();
        in.uv2s = uv2s.empty() ? nullptr : uv2s.data();
        in.indices = indices.data();
        in.index_count = indices.size();
        return in;
    }
};

using Vec3 = std::array<float, 3>;

static Vec3 position(const Mesh &m, uint32_t v) { return { m.positions[v * 3], m.positions[v * 3 + 1], m.positions[v * 3 + 2] }; }
static Vec3 sub(Vec3 a, Vec3 b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
static Vec3 cross(Vec3 a, Vec3 b) { return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] }; }
static float dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static float length(Vec3 a) { return std::sqrt(dot(a, a)); }

// A closed, lumpy icosphere with unique vertices, so a crack-free cut shares every edge between exactly two triangles.
static Mesh rock(int subdivisions) {
    const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
    std::vector<Vec3> verts = { { -1, t, 0 }, { 1, t, 0 }, { -1, -t, 0 }, { 1, -t, 0 }, { 0, -1, t }, { 0, 1, t },
        { 0, -1, -t }, { 0, 1, -t }, { t, 0, -1 }, { t, 0, 1 }, { -t, 0, -1 }, { -t, 0, 1 } };
    // Counter-clockwise seen from outside.
    std::vector<std::array<uint32_t, 3>> faces = { { 0, 11, 5 }, { 0, 5, 1 }, { 0, 1, 7 }, { 0, 7, 10 }, { 0, 10, 11 },
        { 1, 5, 9 }, { 5, 11, 4 }, { 11, 10, 2 }, { 10, 7, 6 }, { 7, 1, 8 }, { 3, 9, 4 }, { 3, 4, 2 }, { 3, 2, 6 },
        { 3, 6, 8 }, { 3, 8, 9 }, { 4, 9, 5 }, { 2, 4, 11 }, { 6, 2, 10 }, { 8, 6, 7 }, { 9, 8, 1 } };
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midpoints;
        auto mid = [&](uint32_t a, uint32_t b) {
            auto key = std::minmax(a, b);
            auto it = midpoints.find(key);
            if (it != midpoints.end()) {
                return it->second;
            }
            verts.push_back({ (verts[a][0] + verts[b][0]) / 2, (verts[a][1] + verts[b][1]) / 2, (verts[a][2] + verts[b][2]) / 2 });
            return midpoints[key] = uint32_t(verts.size() - 1);
        };
        std::vector<std::array<uint32_t, 3>> next;
        for (auto f : faces) {
            uint32_t ab = mid(f[0], f[1]), bc = mid(f[1], f[2]), ca = mid(f[2], f[0]);
            next.insert(next.end(), { { f[0], ab, ca }, { f[1], bc, ab }, { f[2], ca, bc }, { ab, bc, ca } });
        }
        faces.swap(next);
    }
    Mesh m;
    for (Vec3 v : verts) {
        const float len = length(v);
        Vec3 n = { v[0] / len, v[1] / len, v[2] / len };
        const float bump = 1.0f + 0.12f * std::sin(5.0f * n[0]) * std::cos(4.0f * n[1]) + 0.05f * std::sin(13.0f * n[2] + 2.0f * n[0]);
        m.positions.insert(m.positions.end(), { n[0] * bump, n[1] * bump, n[2] * bump });
    }
    for (auto f : faces) {
        m.indices.insert(m.indices.end(), { f[0], f[2], f[1] });  // to clockwise
    }
    // Area-weighted vertex normals of the lumpy surface, as an importer would give.
    m.normals.assign(m.positions.size(), 0.0f);
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        const uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
        const Vec3 face = cross(sub(position(m, c), position(m, a)), sub(position(m, b), position(m, a)));
        for (uint32_t v : { a, b, c }) {
            for (int k = 0; k < 3; ++k) {
                m.normals[v * 3 + k] += face[k];
            }
        }
    }
    for (size_t v = 0; v < m.normals.size(); v += 3) {
        const float len = length({ m.normals[v], m.normals[v + 1], m.normals[v + 2] });
        for (int k = 0; k < 3; ++k) {
            m.normals[v + k] /= len;
        }
    }
    return m;
}

// A cube of six n x n faces, each with its own vertices, normal and UVs: every edge of the cube is a seam.
static Mesh seamed_cube(int n) {
    Mesh m;
    const int axes[6][3] = { { 0, 1, 2 }, { 0, 1, 2 }, { 1, 2, 0 }, { 1, 2, 0 }, { 2, 0, 1 }, { 2, 0, 1 } };
    for (int f = 0; f < 6; ++f) {
        const float side = (f % 2 == 0) ? 1.0f : -1.0f;
        const uint32_t base = uint32_t(m.positions.size() / 3);
        for (int y = 0; y <= n; ++y) {
            for (int x = 0; x <= n; ++x) {
                float p[3], nrm[3] = { 0, 0, 0 };
                p[axes[f][0]] = 2.0f * x / n - 1.0f;
                p[axes[f][1]] = 2.0f * y / n - 1.0f;
                p[axes[f][2]] = side;
                nrm[axes[f][2]] = side;
                m.positions.insert(m.positions.end(), { p[0], p[1], p[2] });
                m.normals.insert(m.normals.end(), { nrm[0], nrm[1], nrm[2] });
                m.uvs.insert(m.uvs.end(), { float(x) / n, float(y) / n });
            }
        }
        auto id = [&](int x, int y) { return base + uint32_t(y * (n + 1) + x); };
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                uint32_t a = id(x, y), b = id(x + 1, y), c = id(x, y + 1), d = id(x + 1, y + 1);
                // Pick the winding that is clockwise seen from outside (outward = cross(p2 - p0, p1 - p0)).
                Vec3 outward = cross(sub(position(m, c), position(m, a)), sub(position(m, b), position(m, a)));
                const bool cw = dot(outward, position(m, a)) > 0;
                if (cw) {
                    m.indices.insert(m.indices.end(), { a, b, c, b, d, c });
                } else {
                    m.indices.insert(m.indices.end(), { a, c, b, b, c, d });
                }
            }
        }
    }
    return m;
}

static std::array<uint32_t, 3> canonical(uint32_t a, uint32_t b, uint32_t c) {
    std::array<uint32_t, 3> t{ a, b, c };
    while (t[0] != std::min({ a, b, c })) {
        t = { t[1], t[2], t[0] };
    }
    return t;
}

static void meshlet_triangles(const ClusterLodData &d, size_t i, std::vector<std::array<uint32_t, 3>> &r_out) {
    const Meshlet &m = d.meshlets.meshlets[i];
    for (uint32_t t = 0; t < m.triangle_count; ++t) {
        uint32_t a, b, c;
        unpack_triangle(d.meshlets.triangles[m.triangle_offset + t], a, b, c);
        const uint32_t *v = &d.meshlets.vertices[m.vertex_offset];
        r_out.push_back({ v[a], v[b], v[c] });
    }
}

// The renderer's test: a level's error in pixels at a 1080-pixel-tall, 60-degree view, from a camera in mesh space.
static float projected_pixels(const LodBounds &b, Vec3 camera) {
    if (b.error == FLT_MAX) {
        return FLT_MAX;
    }
    const float proj = 1.0f / std::tan(30.0f * float(M_PI) / 180.0f);
    const float distance = std::max(length(sub({ b.center[0], b.center[1], b.center[2] }, camera)) - b.radius, 0.01f);
    return b.error / distance * proj * 0.5f * 1080.0f;
}

static std::vector<size_t> select_cut(const ClusterLodData &d, Vec3 camera, float threshold) {
    std::vector<size_t> cut;
    for (size_t i = 0; i < d.lods.size(); ++i) {
        if (projected_pixels(d.lods[i].self, camera) <= threshold && projected_pixels(d.lods[i].parent, camera) > threshold) {
            cut.push_back(i);
        }
    }
    return cut;
}

// Triangles that face against the surface's own normals at their corners: folds.
static size_t count_folds(const Mesh &mesh, const ClusterLodData &d, size_t &r_triangles) {
    size_t folds = 0;
    r_triangles = 0;
    for (size_t i = 0; i < d.lods.size(); ++i) {
        std::vector<std::array<uint32_t, 3>> tris;
        meshlet_triangles(d, i, tris);
        r_triangles += tris.size();
        for (auto t : tris) {
            const Vec3 p0 = position(mesh, t[0]), p1 = position(mesh, t[1]), p2 = position(mesh, t[2]);
            const Vec3 outward = cross(sub(p2, p0), sub(p1, p0));
            Vec3 normal = { 0, 0, 0 };
            for (uint32_t v : t) {
                for (int k = 0; k < 3; ++k) {
                    normal[k] += mesh.normals[v * 3 + k];
                }
            }
            folds += dot(outward, normal) <= 0.0f;
        }
    }
    return folds;
}

static void check_structure(const Mesh &mesh, const ClusterLodData &d, const LodSettings &s) {
    const size_t vertex_count = mesh.positions.size() / 3;
    CHECK(!d.meshlets.meshlets.empty());
    CHECK(d.lods.size() == d.meshlets.meshlets.size());
    CHECK(d.lod0_meshlet_count > 0 && d.lod0_meshlet_count <= d.lods.size());

    // LOD0 is exactly the input, winding included.
    std::map<std::array<uint32_t, 3>, int> expected, lod0;
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        expected[canonical(mesh.indices[i], mesh.indices[i + 1], mesh.indices[i + 2])]++;
    }
    std::vector<std::array<uint32_t, 3>> tris;
    for (size_t i = 0; i < d.lod0_meshlet_count; ++i) {
        meshlet_triangles(d, i, tris);
    }
    for (auto t : tris) {
        lod0[canonical(t[0], t[1], t[2])]++;
    }
    CHECK(lod0 == expected);

    uint32_t previous_depth = 0;
    for (size_t i = 0; i < d.lods.size(); ++i) {
        const Meshlet &m = d.meshlets.meshlets[i];
        const ClusterLod &l = d.lods[i];
        CHECK(m.vertex_count >= 1 && m.vertex_count <= s.max_vertices);
        CHECK(m.triangle_count >= 1 && m.triangle_count <= s.max_triangles);
        std::set<uint32_t> unique;
        for (uint32_t v = 0; v < m.vertex_count; ++v) {
            CHECK(d.meshlets.vertices[m.vertex_offset + v] < vertex_count);
            unique.insert(d.meshlets.vertices[m.vertex_offset + v]);
        }
        CHECK(unique.size() == m.vertex_count);
        for (uint32_t t = 0; t < m.triangle_count; ++t) {
            uint32_t a, b, c;
            unpack_triangle(d.meshlets.triangles[m.triangle_offset + t], a, b, c);
            CHECK(a < m.vertex_count && b < m.vertex_count && c < m.vertex_count);
        }
        // LOD0 first, then by depth.
        CHECK((i < d.lod0_meshlet_count) == (l.depth == 0));
        CHECK(l.depth >= previous_depth);
        previous_depth = l.depth;
        if (l.depth == 0) {
            CHECK(l.self.error == 0.0f);
        }
        // Monotonic: the parent's error is no smaller and its sphere holds the meshlet's own.
        CHECK(l.self.error >= 0.0f && std::isfinite(l.self.error));
        CHECK(l.parent.error >= l.self.error);
        if (l.parent.error != FLT_MAX) {
            const float gap = length(sub({ l.parent.center[0], l.parent.center[1], l.parent.center[2] },
                                         { l.self.center[0], l.self.center[1], l.self.center[2] }));
            CHECK(gap + l.self.radius <= l.parent.radius * 1.0001f + 1e-5f);
        }
    }
}

// On a closed surface around the origin, every meshlet's backface cone points out of it, as Godot's front faces do.
static void check_cones_point_out(const ClusterLodData &d) {
    size_t tested = 0;
    for (const Meshlet &m : d.meshlets.meshlets) {
        if (m.cone_cutoff < 1.0f) {
            ++tested;
            CHECK(dot({ m.cone_axis[0], m.cone_axis[1], m.cone_axis[2] }, { m.center[0], m.center[1], m.center[2] }) > 0.0f);
        }
    }
    CHECK(tested * 2 > d.meshlets.meshlets.size());
}

// No cracks, no overlap, consistent winding: every directed edge of the cut is matched by its reverse as often as it
// appears. With p_manifold, exactly once each. Without, an edge may carry a closed fin: one triangle drawn with both
// windings, which meshoptimizer's simplifier can leave where locked seams meet (see test_stuck_groups_keep_their_borders).
static bool watertight(const std::vector<std::array<uint32_t, 3>> &p_tris, const std::vector<unsigned int> &p_remap,
        bool p_manifold = true) {
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (auto t : p_tris) {
        for (int k = 0; k < 3; ++k) {
            edges[{ p_remap[t[k]], p_remap[t[(k + 1) % 3]] }]++;
        }
    }
    for (const auto &[edge, count] : edges) {
        auto reverse = edges.find({ edge.second, edge.first });
        if (reverse == edges.end() || reverse->second != count || (p_manifold && count != 1)) {
            return false;
        }
    }
    return true;
}

// Cuts from 200 random cameras, 0.3 to 200 units away, at three thresholds: returns how many aren't watertight, and
// counts in r_mixed the cuts that draw more than one level, which are the ones a crack can hide in.
static int sweep_cuts(const Mesh &p_mesh, const ClusterLodData &p_data, int &r_mixed, bool p_manifold = true) {
    std::vector<unsigned int> remap(p_mesh.positions.size() / 3);
    meshopt_generatePositionRemap(remap.data(), p_mesh.positions.data(), remap.size(), sizeof(float) * 3);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    int bad = 0;
    r_mixed = 0;
    for (int trial = 0; trial < 200; ++trial) {
        Vec3 dir = { unit(rng), unit(rng), unit(rng) };
        const float len = std::max(length(dir), 1e-3f);
        const float distance = std::exp(std::uniform_real_distribution<float>(std::log(0.3f), std::log(200.0f))(rng));
        const Vec3 camera = { dir[0] / len * distance, dir[1] / len * distance, dir[2] / len * distance };
        for (float threshold : { 0.5f, 1.0f, 4.0f }) {
            std::vector<std::array<uint32_t, 3>> tris;
            std::set<uint32_t> depths;
            for (size_t i : select_cut(p_data, camera, threshold)) {
                meshlet_triangles(p_data, i, tris);
                depths.insert(p_data.lods[i].depth);
            }
            bad += !watertight(tris, remap, p_manifold);
            r_mixed += depths.size() > 1;
        }
    }
    return bad;
}

static void test_rock() {
    const Mesh mesh = rock(5);  // 20,480 triangles
    const LodSettings s;
    const ClusterLodData d = build_cluster_lod(mesh.input(), s);
    check_structure(mesh, d, s);
    uint32_t max_depth = d.lods.back().depth;
    CHECK(max_depth >= 3);
    size_t terminal = 0;
    for (const ClusterLod &l : d.lods) {
        terminal += l.parent.error == FLT_MAX;
    }
    CHECK(terminal > 0);

    check_cones_point_out(d);
    int mixed = 0;
    CHECK(sweep_cuts(mesh, d, mixed) == 0);
    CHECK(mixed >= 100);

    // Hardly any triangle folds over, on any level. The simplifier folds a few at every normal weight (0.002 to 0.06% of
    // a mesh's triangles across weights 0.5 to 2), so none at all would hang on chance.
    size_t triangles = 0;
    const size_t folds = count_folds(mesh, d, triangles);
    CHECK(folds * 10000 <= triangles);  // at most 0.01%
    // Farther views draw fewer triangles.
    size_t previous = SIZE_MAX;
    for (float distance : { 1.5f, 15.0f, 150.0f }) {
        std::vector<std::array<uint32_t, 3>> tris;
        for (size_t i : select_cut(d, { 0, 0, distance }, 1.0f)) {
            meshlet_triangles(d, i, tris);
        }
        CHECK(tris.size() < previous);
        previous = tris.size();
    }

    // Seen from very far, the cut is the coarsest level: a small fraction of the source.
    std::vector<std::array<uint32_t, 3>> far;
    for (size_t i : select_cut(d, { 0, 0, 1e6f }, 1.0f)) {
        meshlet_triangles(d, i, far);
    }
    CHECK(!far.empty() && far.size() * 20 < mesh.indices.size() / 3);
    std::printf("rock: %zu meshlets (%u LOD0), %u levels, %zu triangles from far away of %zu\n", d.lods.size(),
            d.lod0_meshlet_count, max_depth + 1, far.size(), mesh.indices.size() / 3);
}

// The rock with its cap above `z_cut` split off: those triangles get their own vertices with a different UV each, so
// every cap vertex is a protected seam and the cap's groups stop simplifying at LOD0 while the rest carries on. The
// cap's border has to stay where it is in every coarser level next to it, or cuts that draw both crack.
//
// A seam on every edge is extreme, and meshoptimizer's simplifier folds a few triangles against it: about 0.025% over
// cap heights from -0.9 to 0.9, at most 0.093% at one height, with or without the builder's border locks, and no
// simplifier option removes them. Each fold is within its level's error, so it is under the threshold wherever that
// level is drawn, and it can pair with its neighbour into a closed fin. So these cuts are checked for cracks and
// overlap but not for manifold edges, and the folds are bounded.
static Mesh capped_rock(float z_cut) {
    const Mesh src = rock(5);
    Mesh m;
    m.positions = src.positions;
    m.normals = src.normals;
    m.uvs.assign(src.positions.size() / 3 * 2, 0.0f);
    for (size_t i = 0; i < src.indices.size(); i += 3) {
        const uint32_t t[3] = { src.indices[i], src.indices[i + 1], src.indices[i + 2] };
        const float z = (position(src, t[0])[2] + position(src, t[1])[2] + position(src, t[2])[2]) / 3.0f;
        if (z <= z_cut) {
            m.indices.insert(m.indices.end(), { t[0], t[1], t[2] });
            continue;
        }
        for (uint32_t v : t) {
            const Vec3 p = position(src, v);
            m.positions.insert(m.positions.end(), { p[0], p[1], p[2] });
            m.normals.insert(m.normals.end(), { src.normals[v * 3], src.normals[v * 3 + 1], src.normals[v * 3 + 2] });
            m.uvs.insert(m.uvs.end(), { float(i / 3) + 1.0f, 0.5f });
            m.indices.push_back(uint32_t(m.positions.size() / 3 - 1));
        }
    }
    return m;
}

static void test_stuck_groups_keep_their_borders() {
    for (float z_cut : { 0.6f, 0.2f, -0.05f, -0.3f }) {
        const Mesh mesh = capped_rock(z_cut);
        const LodSettings s;
        const ClusterLodData d = build_cluster_lod(mesh.input(), s);
        check_structure(mesh, d, s);
        // Both kinds of group are there: stuck at LOD0, and simplifying past it.
        size_t stuck_lod0 = 0;
        for (const ClusterLod &l : d.lods) {
            stuck_lod0 += l.depth == 0 && l.parent.error == FLT_MAX;
        }
        CHECK(stuck_lod0 > 0 && d.lods.back().depth >= 3);
        int mixed = 0;
        const int bad = sweep_cuts(mesh, d, mixed, false);
        CHECK(bad == 0);
        CHECK(mixed >= 100);
        size_t triangles = 0;
        const size_t folds = count_folds(mesh, d, triangles);
        CHECK(folds * 400 < triangles);  // under 0.25%
        std::printf("capped rock at z %.1f: %zu meshlets stuck at LOD0, %d of 600 cuts mix levels, %d crack, %zu folds in %zu triangles\n",
                z_cut, stuck_lod0, mixed, bad, folds, triangles);
    }
}

// Seams in the second UV set are kept like the first's: the capped rock with its cap's UVs moved to UV2 still stops
// the cap at LOD0.
static void test_second_uv_seams_are_kept() {
    Mesh mesh = capped_rock(0.2f);
    mesh.uv2s = mesh.uvs;
    mesh.uvs.clear();
    const LodSettings s;
    const ClusterLodData d = build_cluster_lod(mesh.input(), s);
    check_structure(mesh, d, s);
    size_t stuck_lod0 = 0;
    for (const ClusterLod &l : d.lods) {
        stuck_lod0 += l.depth == 0 && l.parent.error == FLT_MAX;
    }
    CHECK(stuck_lod0 > 0);
    int mixed = 0;
    CHECK(sweep_cuts(mesh, d, mixed, false) == 0);
}

// Without normals, or with UVs only, the builder still simplifies and keeps the input exact at LOD0.
static void test_attribute_subsets() {
    Mesh positions_only = rock(4);
    positions_only.normals.clear();
    Mesh uvs_only = seamed_cube(24);
    uvs_only.normals.clear();
    for (const Mesh *mesh : { &positions_only, &uvs_only }) {
        const LodSettings s;
        const ClusterLodData d = build_cluster_lod(mesh->input(), s);
        check_structure(*mesh, d, s);
        CHECK(d.lods.back().depth >= 2);
        int mixed = 0;
        CHECK(sweep_cuts(*mesh, d, mixed) == 0);
    }
}

static void test_seams_stay_closed() {
    const Mesh mesh = seamed_cube(24);
    const LodSettings s;
    const ClusterLodData d = build_cluster_lod(mesh.input(), s);
    check_structure(mesh, d, s);
    std::vector<unsigned int> remap(mesh.positions.size() / 3);
    meshopt_generatePositionRemap(remap.data(), mesh.positions.data(), remap.size(), sizeof(float) * 3);
    for (float distance : { 1.5f, 5.0f, 30.0f, 1e5f }) {
        std::vector<std::array<uint32_t, 3>> tris;
        for (size_t i : select_cut(d, { distance, distance * 0.3f, distance * 0.7f }, 1.0f)) {
            meshlet_triangles(d, i, tris);
        }
        CHECK(watertight(tris, remap));
    }
}

static void test_no_simplify_keeps_lod0_only() {
    const Mesh mesh = rock(4);
    LodSettings s;
    s.simplify = false;
    const ClusterLodData d = build_cluster_lod(mesh.input(), s);
    check_structure(mesh, d, s);
    CHECK(d.lod0_meshlet_count == d.lods.size());
    for (const ClusterLod &l : d.lods) {
        CHECK(l.depth == 0 && l.parent.error == FLT_MAX);
    }
}

static void test_one_meshlet_is_terminal() {
    Mesh mesh;
    mesh.positions = { 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0 };
    mesh.indices = { 0, 1, 2, 2, 1, 3 };
    const ClusterLodData d = build_cluster_lod(mesh.input());
    CHECK(d.lods.size() == 1 && d.lod0_meshlet_count == 1);
    CHECK(d.lods.size() == 1 && d.lods[0].parent.error == FLT_MAX);
}

static void test_rejects_invalid_input() {
    Mesh mesh;
    mesh.positions = { 0, 0, 0, 0, 1, 0, 1, 0, 0 };
    mesh.indices = { 0, 1, 3 };
    CHECK(build_cluster_lod(mesh.input()).lods.empty());
    mesh.indices = { 0, 1 };
    CHECK(build_cluster_lod(mesh.input()).lods.empty());

    mesh.indices = { 0, 1, 2 };
    CHECK(build_cluster_lod(mesh.input()).lods.size() == 1);
    LodSettings s;
    s.max_vertices = 257;
    CHECK(build_cluster_lod(mesh.input(), s).lods.empty());
    s = LodSettings();
    s.max_triangles = 300;
    CHECK(build_cluster_lod(mesh.input(), s).lods.empty());
    s = LodSettings();
    s.partition_size = 0;
    CHECK(build_cluster_lod(mesh.input(), s).lods.empty());
}

int main() {
    test_rock();
    test_stuck_groups_keep_their_borders();
    test_attribute_subsets();
    test_second_uv_seams_are_kept();
    test_seams_stay_closed();
    test_no_simplify_keeps_lod0_only();
    test_one_meshlet_is_terminal();
    test_rejects_invalid_input();
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all cluster LOD checks passed\n");
    return 0;
}
