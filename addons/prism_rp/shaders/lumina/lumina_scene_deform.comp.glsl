#version 460

// Copies one surface of a skinned or blend-shape mesh instance, as Godot's skinning pass left it this frame, into the
// instance's own range of the scene mirror's pools (LuminaSceneMirror::_update_deformed), for its BLAS to rebuild from.
//
// Thread i writes triangle corner i (its vertex index and position) and vertex i (its attributes). Indices, UVs and
// colours come from the source range: the shared mesh the first time, the instance's own range after that. Positions
// and normals come from Godot's deformed vertex buffer, laid out as Godot's skeleton.glsl writes it: three floats of
// position per vertex, then normal_stride words of normal and tangent per vertex from normal_offset. A surface Godot
// doesn't deform copies its positions from the source range instead.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) restrict readonly buffer DeformedVertices { uint data[]; } u_deformed;
// The mirror's pools, as lumina_scene_common.glsl reads them. Source and destination ranges may be the same.
layout(set = 0, binding = 1, std430) buffer Positions { float data[]; } u_positions;
layout(set = 0, binding = 2, std430) buffer Indices { uint data[]; } u_indices;
layout(set = 0, binding = 3, std430) buffer Attributes { uvec4 data[]; } u_attributes;

#define DEFORM_FROM_GODOT 1u   // positions and normals from u_deformed; else positions from the source range
#define DEFORM_HAS_NORMAL 2u   // Godot's stream has a normal first in each vertex's normal_stride words

layout(push_constant, std430) uniform PushConstants {
    uint src_corner_base;
    uint dst_corner_base;
    uint corner_count;
    uint src_vertex_base;
    uint dst_vertex_base;
    uint vertex_count;
    uint normal_offset;   // in words
    uint normal_stride;   // words per vertex
    uint flags;
    uint _pad0;
    uint _pad1;
    uint _pad2;
} pc;

// Godot's octahedral normal: two unorm16 in [0, 1] mapped to [-1, 1] (skeleton.glsl's decode_uint_oct_to_norm).
vec3 godot_oct_decode(uint word) {
    vec2 e = vec2(uvec2(word, word >> 16u) & uvec2(0xFFFFu)) / 65535.0 * 2.0 - 1.0;
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-v.z, 0.0);
    v.xy += t * -sign(v.xy);
    return normalize(v);
}

// The mirror's attribute normal: octahedral as snorm16x2 (LuminaSceneMirror's pack_oct_normal).
uint mirror_oct_encode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 e = n.xy;
    if (n.z < 0.0) {
        e = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return packSnorm2x16(e);
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    bool from_godot = (pc.flags & DEFORM_FROM_GODOT) != 0u;

    if (i < pc.corner_count) {
        uint src = pc.src_corner_base + i;
        uint dst = pc.dst_corner_base + i;
        uint vertex = u_indices.data[src];
        vec3 p;
        if (from_godot) {
            p = uintBitsToFloat(uvec3(u_deformed.data[vertex * 3u], u_deformed.data[vertex * 3u + 1u], u_deformed.data[vertex * 3u + 2u]));
        } else {
            p = vec3(u_positions.data[src * 3u], u_positions.data[src * 3u + 1u], u_positions.data[src * 3u + 2u]);
        }
        u_indices.data[dst] = vertex;
        u_positions.data[dst * 3u] = p.x;
        u_positions.data[dst * 3u + 1u] = p.y;
        u_positions.data[dst * 3u + 2u] = p.z;
    }

    if (i < pc.vertex_count) {
        uvec4 attributes = u_attributes.data[pc.src_vertex_base + i];
        if (from_godot && (pc.flags & DEFORM_HAS_NORMAL) != 0u) {
            attributes.w = mirror_oct_encode(godot_oct_decode(u_deformed.data[pc.normal_offset + i * pc.normal_stride]));
        }
        u_attributes.data[pc.dst_vertex_base + i] = attributes;
    }
}
