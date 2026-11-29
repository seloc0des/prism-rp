#version 460
#extension GL_GOOGLE_include_directive : require

// ============================================================================
// Prism RP — Track B visibility-buffer debug view
// Paints every pixel Track B drew a colour of its instance (mode 1) or its meshlet (mode 2), into
// Godot's HDR colour buffer after its opaque pass. Every other pixel keeps Forward+'s colour.
// ============================================================================

#include "visibility_common.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform usampler2D u_vis_buffer;
layout(set = 0, binding = 1, rgba16f) uniform writeonly image2D u_color;

const uint PRISM_DEBUG_VIEW_INSTANCES = 1u;
const uint PRISM_DEBUG_VIEW_MESHLETS  = 2u;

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
    uint id = pc.mode == PRISM_DEBUG_VIEW_MESHLETS ? (instance_id * 0x9E3779B9u) ^ meshlet_id : instance_id;
    imageStore(u_color, p, vec4(id_color(id), 1.0));
}
