#version 460
#extension GL_GOOGLE_include_directive : require

// ============================================================================
// Prism RP — Track B visibility-buffer debug view
// Paints every pixel Track B drew a colour of its instance (mode 1), its meshlet (mode 2) or its meshlet's LOD level
// (mode 3: full detail green, then yellow, orange, red, magenta, blue and cyan as levels coarsen), into Godot's HDR
// colour buffer after its opaque pass. Every other pixel keeps Forward+'s colour.
// ============================================================================

#include "visibility_common.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform usampler2D u_vis_buffer;
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D u_color;

layout(set = 0, binding = 2, std430) readonly buffer InstanceBuffer {
    GpuInstance b_instances[];
};

// One LOD record per meshlet, at the meshlet's index in the scene-wide meshlet buffer
layout(set = 0, binding = 3, std430) readonly buffer MeshletLodBuffer {
    GpuMeshletLod b_meshlet_lods[];
};

const uint PRISM_DEBUG_VIEW_INSTANCES = 1u;
const uint PRISM_DEBUG_VIEW_MESHLETS  = 2u;
const uint PRISM_DEBUG_VIEW_LOD       = 3u;

const vec3 LOD_COLORS[7] = vec3[](vec3(0.1, 0.9, 0.2), vec3(0.95, 0.9, 0.1), vec3(1.0, 0.55, 0.05),
                                  vec3(0.95, 0.15, 0.1), vec3(0.9, 0.2, 0.9), vec3(0.2, 0.35, 1.0), vec3(0.1, 0.9, 0.95));

layout(push_constant) uniform DebugViewPushConstants {
    uvec2 size;
    uint  mode;   // PRISM_DEBUG_VIEW_*
    uint  _pad0;
} pc;

// A bright colour per id, spread so neighbouring ids differ.
vec3 id_color(uint id) {
    uint h = id * 2654435761u;
    h ^= h >> 16u;
    h *= 0x45d9f3bu;
    h ^= h >> 16u;
    return vec3(uvec3(h, h >> 8u, h >> 16u) & 0xFFu) / 255.0 * 0.8 + 0.2;
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(uvec2(p), pc.size))) {
        return;
    }
    uvec2 payload = texelFetch(u_vis_buffer, p, 0).xy;
    if (vis_payload_is_empty(payload)) {
        return;
    }
    uint instance_id;
    uint meshlet_id;
    uint primitive_id;
    bool alpha_tested;
    unpack_visibility_payload(payload, instance_id, meshlet_id, primitive_id, alpha_tested);
    vec3 color;
    if (pc.mode == PRISM_DEBUG_VIEW_LOD) {
        uint depth = b_meshlet_lods[b_instances[instance_id].meshlet_offset + meshlet_id].depth;
        color = LOD_COLORS[min(depth, 6u)];
    } else {
        color = id_color(pc.mode == PRISM_DEBUG_VIEW_MESHLETS ? (instance_id * 0x9E3779B9u) ^ meshlet_id : instance_id);
    }
    imageStore(u_color, p, vec4(color, 1.0));
}
