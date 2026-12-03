#pragma once

// Godot-independent meshlet types, which cluster_lod_builder.h builds: meshlets of at most 64 vertices / 124
// triangles (the roadmap's Track B budget, sized for VK_EXT_mesh_shader and NVIDIA's preferred 126-primitive limit),
// each with a bounding sphere and a backface normal cone.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace prism::meshlet {

struct Meshlet {
    uint32_t vertex_offset = 0;     // into MeshletData::vertices
    uint32_t triangle_offset = 0;   // into MeshletData::triangles (one packed uint32 per triangle)
    uint32_t vertex_count = 0;
    uint32_t triangle_count = 0;
    float center[3] = {0, 0, 0};    // bounding sphere
    float radius = 0.0f;
    float cone_apex[3] = {0, 0, 0}; // backface cone: reject when dot(normalize(apex - eye), axis) >= cutoff
    float cone_axis[3] = {0, 0, 0};
    float cone_cutoff = 1.0f;       // cos(half angle); >= 1 means the cone is degenerate (never reject)
};

struct MeshletData {
    std::vector<Meshlet> meshlets;
    std::vector<uint32_t> vertices;   // meshlet-local vertex -> mesh vertex index
    std::vector<uint32_t> triangles;  // per triangle: local indices packed a | b << 8 | c << 16
};

inline void unpack_triangle(uint32_t p_packed, uint32_t &r_a, uint32_t &r_b, uint32_t &r_c) {
    r_a = p_packed & 0xffu;
    r_b = (p_packed >> 8) & 0xffu;
    r_c = (p_packed >> 16) & 0xffu;
}

} // namespace prism::meshlet
