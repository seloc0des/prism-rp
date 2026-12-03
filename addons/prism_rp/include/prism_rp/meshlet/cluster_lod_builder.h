#pragma once

// Godot-independent cluster LOD builder for Track B, on meshoptimizer's clusterlod.h (vendored in
// addons/prism_rp/thirdparty/clusterlod). The mesh's own meshlets are LOD0. Groups of neighbouring meshlets are then
// merged and simplified with their shared borders locked, and the result split into coarser meshlets, level after
// level, until simplification stops paying. Every meshlet records the bounds and error of its own level and of the
// coarser level that replaces it, so from any viewpoint the renderer can draw exactly one crack-free cut: each meshlet
// whose own error projects to at most the threshold and whose parent's projects to more. Siblings carry bit-identical
// copies of their parent's bounds, so they always decide alike.

#include "prism_rp/meshlet/meshlet_builder.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism::meshlet {

// A level's bounding sphere and simplification error, in mesh space. A parent's sphere contains its children's and
// its error is at least theirs, which keeps the cut unique.
struct LodBounds {
    float center[3] = {0, 0, 0};
    float radius = 0.0f;
    float error = 0.0f;  // FLT_MAX: nothing coarser replaces this level
};

struct ClusterLod {
    LodBounds self;      // the level this meshlet belongs to; error 0 for LOD0
    LodBounds parent;    // the coarser level that replaces it
    uint32_t depth = 0;  // 0 for LOD0
};

struct LodSettings {
    uint32_t max_vertices = 64;
    uint32_t max_triangles = 124;
    uint32_t partition_size = 16;  // meshlets merged per group (groups may reach a third more)
    // Godot treats clockwise triangles as front-facing; see Settings::clockwise_front_faces.
    bool clockwise_front_faces = true;
    // Off: LOD0 only, every meshlet terminal. For alpha-tested surfaces, where simplifying cards thins them.
    bool simplify = true;
};

struct LodInput {
    const float *positions = nullptr;  // float3 per vertex, tightly packed
    size_t vertex_count = 0;
    const float *normals = nullptr;    // optional float3 per vertex: weighs simplification error, and hard edges are kept
    const float *uvs = nullptr;        // optional float2 per vertex: UV seams are kept
    const uint32_t *indices = nullptr;
    size_t index_count = 0;
};

struct ClusterLodData {
    MeshletData meshlets;          // LOD0 first, then by depth; triangles index the input vertex buffer through vertices
    std::vector<ClusterLod> lods;  // one per meshlet
    uint32_t lod0_meshlet_count = 0;
};

// Returns empty data for empty or invalid input (index count not a multiple of 3, or an index out of range) or settings
// outside clusterlod's limits (3-256 vertices, 4-256 triangles).
ClusterLodData build_cluster_lod(const LodInput &p_input, const LodSettings &p_settings = LodSettings());

} // namespace prism::meshlet
