#include "prism_rp/meshlet/cluster_lod_builder.h"

#include <meshoptimizer.h>

#include "../../thirdparty/clusterlod/clusterlod.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <utility>

namespace prism::meshlet {

namespace {

struct PendingCluster {
    ClusterLod lod;
    std::vector<uint32_t> vertices;
    std::vector<unsigned char> triangles;  // three local indices per triangle, in the input's winding
};

LodBounds to_lod_bounds(const clodBounds &p_bounds) {
    LodBounds out;
    for (int k = 0; k < 3; ++k) {
        out.center[k] = p_bounds.center[k];
    }
    out.radius = p_bounds.radius;
    out.error = p_bounds.error;
    return out;
}

// Normals, UVs and second UVs, interleaved, as clusterlod reads them; returns the floats per vertex.
size_t interleave_attributes(const LodInput &p_input, std::vector<float> &r_attributes) {
    const size_t stride = (p_input.normals ? 3 : 0) + (p_input.uvs ? 2 : 0) + (p_input.uv2s ? 2 : 0);
    r_attributes.resize(stride * p_input.vertex_count);
    for (size_t v = 0; v < p_input.vertex_count; ++v) {
        float *out = r_attributes.data() + v * stride;
        if (p_input.normals) {
            out[0] = p_input.normals[v * 3 + 0];
            out[1] = p_input.normals[v * 3 + 1];
            out[2] = p_input.normals[v * 3 + 2];
            out += 3;
        }
        if (p_input.uvs) {
            out[0] = p_input.uvs[v * 2 + 0];
            out[1] = p_input.uvs[v * 2 + 1];
            out += 2;
        }
        if (p_input.uv2s) {
            out[0] = p_input.uv2s[v * 2 + 0];
            out[1] = p_input.uv2s[v * 2 + 1];
        }
    }
    return stride;
}

clodConfig make_config(const LodSettings &p_settings) {
    clodConfig config = clodDefaultConfig(p_settings.max_triangles);
    config.max_vertices = p_settings.max_vertices;
    config.partition_size = p_settings.partition_size;
    // Sloppy simplification ignores topology and its error is a guess. A group it would have rescued stays terminal
    // and keeps its triangles instead.
    config.simplify_fallback_sloppy = false;
    if (!p_settings.simplify) {
        config.simplify_ratio = 1.0f;  // asks for no reduction, so every group comes out terminal
    }
    return config;
}

// Locks the border of every group that stops simplifying. clusterlod locks only the vertices two groups share at the
// current level, and a stuck group drops out of the levels above, so without this a neighbour's coarser levels would
// collapse along the stuck group's border and open a crack between the two in any cut that draws both. clusterlod ORs
// clodMesh::vertex_lock into its locks at every level, per vertex, so every vertex at a locked position gets the bit.
class StuckBorderLocks {
public:
    explicit StuckBorderLocks(const LodInput &p_input) :
            remap(p_input.vertex_count), locks(p_input.vertex_count, 0), root_locked(p_input.vertex_count, 0) {
        meshopt_generatePositionRemap(remap.data(), p_input.positions, p_input.vertex_count, sizeof(float) * 3);
        // Vertices by the position they share, as compressed rows.
        row_start.assign(p_input.vertex_count + 1, 0);
        for (unsigned int root : remap) {
            row_start[root + 1]++;
        }
        for (size_t r = 0; r < p_input.vertex_count; ++r) {
            row_start[r + 1] += row_start[r];
        }
        rows.resize(p_input.vertex_count);
        std::vector<uint32_t> fill(row_start.begin(), row_start.end() - 1);
        for (uint32_t v = 0; v < p_input.vertex_count; ++v) {
            rows[fill[remap[v]]++] = v;
        }
    }

    const unsigned char *data() const { return locks.data(); }

    void lock_group(const clodCluster *p_clusters, size_t p_cluster_count) {
        for (size_t i = 0; i < p_cluster_count; ++i) {
            for (size_t k = 0; k < p_clusters[i].index_count; ++k) {
                const unsigned int root = remap[p_clusters[i].indices[k]];
                if (root_locked[root]) {
                    continue;
                }
                root_locked[root] = 1;
                for (uint32_t j = row_start[root]; j < row_start[root + 1]; ++j) {
                    locks[rows[j]] = meshopt_SimplifyVertex_Lock;
                }
            }
        }
    }

private:
    std::vector<unsigned int> remap;  // the same position remap clodBuild makes
    std::vector<unsigned char> locks;
    std::vector<unsigned char> root_locked;
    std::vector<uint32_t> row_start;
    std::vector<uint32_t> rows;
};

void append_meshlet(const PendingCluster &p_cluster, const LodInput &p_input, bool p_clockwise, ClusterLodData &r_out) {
    const size_t triangle_count = p_cluster.triangles.size() / 3;
    // meshoptimizer's normal cones assume counter-clockwise front faces.
    std::vector<unsigned char> cone_triangles = p_cluster.triangles;
    if (p_clockwise) {
        for (size_t t = 0; t < triangle_count; ++t) {
            std::swap(cone_triangles[t * 3 + 1], cone_triangles[t * 3 + 2]);
        }
    }
    const meshopt_Bounds b = meshopt_computeMeshletBounds(p_cluster.vertices.data(), cone_triangles.data(), triangle_count,
            p_input.positions, p_input.vertex_count, sizeof(float) * 3);

    Meshlet m;
    m.vertex_offset = static_cast<uint32_t>(r_out.meshlets.vertices.size());
    m.triangle_offset = static_cast<uint32_t>(r_out.meshlets.triangles.size());
    m.vertex_count = static_cast<uint32_t>(p_cluster.vertices.size());
    m.triangle_count = static_cast<uint32_t>(triangle_count);
    for (int k = 0; k < 3; ++k) {
        m.center[k] = b.center[k];
        m.cone_apex[k] = b.cone_apex[k];
        m.cone_axis[k] = b.cone_axis[k];
    }
    m.radius = b.radius;
    m.cone_cutoff = b.cone_cutoff;

    r_out.meshlets.vertices.insert(r_out.meshlets.vertices.end(), p_cluster.vertices.begin(), p_cluster.vertices.end());
    for (size_t t = 0; t < triangle_count; ++t) {
        const unsigned char *tri = &p_cluster.triangles[t * 3];
        r_out.meshlets.triangles.push_back(uint32_t(tri[0]) | (uint32_t(tri[1]) << 8) | (uint32_t(tri[2]) << 16));
    }
    r_out.meshlets.meshlets.push_back(m);
    r_out.lods.push_back(p_cluster.lod);
}

} // namespace

void pack_gpu_meshlets(const ClusterLodData &p_data, uint8_t *p_dst) {
    for (const Meshlet &m : p_data.meshlets.meshlets) {
        GpuMeshlet g = {};
        g.vertex_offset = m.vertex_offset;
        g.triangle_offset = m.triangle_offset;
        g.vertex_count = m.vertex_count;
        g.triangle_count = m.triangle_count;
        std::memcpy(g.center, m.center, sizeof(g.center));
        g.radius = m.radius;
        std::memcpy(g.cone_apex, m.cone_apex, sizeof(g.cone_apex));
        std::memcpy(g.cone_axis, m.cone_axis, sizeof(g.cone_axis));
        g.cone_cutoff = m.cone_cutoff;
        std::memcpy(p_dst, &g, sizeof(g));
        p_dst += sizeof(g);
    }
}

void pack_gpu_meshlet_lods(const ClusterLodData &p_data, uint8_t *p_dst) {
    for (const ClusterLod &l : p_data.lods) {
        GpuMeshletLod g = {};
        std::memcpy(g.self_center, l.self.center, sizeof(g.self_center));
        g.self_radius = l.self.radius;
        std::memcpy(g.parent_center, l.parent.center, sizeof(g.parent_center));
        g.parent_radius = l.parent.radius;
        g.self_error = l.self.error;
        g.parent_error = l.parent.error;
        g.depth = l.depth;
        std::memcpy(p_dst, &g, sizeof(g));
        p_dst += sizeof(g);
    }
}

ClusterLodData build_cluster_lod(const LodInput &p_input, const LodSettings &p_settings) {
    ClusterLodData out;
    if (p_input.positions == nullptr || p_input.indices == nullptr || p_input.vertex_count == 0 || p_input.index_count == 0 ||
            p_input.index_count % 3 != 0) {
        return out;
    }
    // clusterlod's limits, and the 8-bit local indices the packed triangles hold.
    if (p_settings.max_vertices < 3 || p_settings.max_vertices > 256 || p_settings.max_triangles < 4 ||
            p_settings.max_triangles > 256 || p_settings.partition_size == 0) {
        return out;
    }
    for (size_t i = 0; i < p_input.index_count; ++i) {
        if (p_input.indices[i] >= p_input.vertex_count) {
            return out;
        }
    }

    std::vector<float> attributes;
    const size_t attribute_stride = interleave_attributes(p_input, attributes);
    // Normal changes count in a level's error, so coarse levels keep their triangles where shading would change. At
    // Gate 3's viewpoint through TAA, 1.0 holds FLIP's 99th percentile against full detail under 0.1 (0.5 gave 0.12) for
    // about 12% more drawn meshlets, cheaper than halving the threshold. Changing it means bumping
    // TrackBDataHeader::BUILDER_REVISION (engine/patches/0009), so imports redo their hierarchies.
    const float normal_weights[3] = { 1.0f, 1.0f, 1.0f };

    clodMesh mesh = {};
    mesh.indices = p_input.indices;
    mesh.index_count = p_input.index_count;
    mesh.vertex_count = p_input.vertex_count;
    mesh.vertex_positions = p_input.positions;
    mesh.vertex_positions_stride = sizeof(float) * 3;
    mesh.vertex_attributes = attribute_stride ? attributes.data() : nullptr;
    mesh.vertex_attributes_stride = attribute_stride * sizeof(float);
    mesh.attribute_weights = p_input.normals ? normal_weights : nullptr;
    mesh.attribute_count = p_input.normals ? 3 : 0;
    // Collapses may cross smooth attribute changes but not seams: a vertex whose normal or either UV differs from
    // another at the same position stays.
    mesh.attribute_protect_mask = (1u << attribute_stride) - 1u;
    StuckBorderLocks stuck_borders(p_input);
    mesh.vertex_lock = stuck_borders.data();

    std::vector<LodBounds> group_bounds;  // by the id the callback returns, which clusters cite as clodCluster::refined
    std::vector<PendingCluster> pending;
    clodBuild(make_config(p_settings), mesh, [&](clodGroup p_group, const clodCluster *p_clusters, size_t p_cluster_count) -> int {
        const LodBounds parent = to_lod_bounds(p_group.simplified);
        if (p_group.simplified.error == FLT_MAX) {
            stuck_borders.lock_group(p_clusters, p_cluster_count);
        }
        for (size_t i = 0; i < p_cluster_count; ++i) {
            const clodCluster &c = p_clusters[i];
            PendingCluster cluster;
            if (c.refined < 0) {
                cluster.lod.self = to_lod_bounds(c.bounds);
                cluster.lod.self.error = 0.0f;
            } else {
                cluster.lod.self = group_bounds[c.refined];
            }
            cluster.lod.parent = parent;
            cluster.lod.depth = static_cast<uint32_t>(p_group.depth);
            cluster.vertices.resize(c.vertex_count);
            cluster.triangles.resize(c.index_count);
            clodLocalIndices(cluster.vertices.data(), cluster.triangles.data(), c.indices, c.index_count);
            pending.push_back(std::move(cluster));
        }
        group_bounds.push_back(to_lod_bounds(p_group.simplified));
        return static_cast<int>(group_bounds.size() - 1);
    });

    std::stable_sort(pending.begin(), pending.end(),
            [](const PendingCluster &a, const PendingCluster &b) { return a.lod.depth < b.lod.depth; });
    for (const PendingCluster &cluster : pending) {
        out.lod0_meshlet_count += cluster.lod.depth == 0 ? 1 : 0;
        append_meshlet(cluster, p_input, p_settings.clockwise_front_faces, out);
    }
    return out;
}

} // namespace prism::meshlet
