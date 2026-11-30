#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

#include "vis_surface.glsl"

// ============================================================================
// Prism RP — Track B normal_roughness resolve
// Runs after the visibility raster, on vis_tile_classify's work items (see vis_surface.glsl), and writes Forward+'s
// normal_roughness buffer for the pixels Track B drew, encoded as Godot's depth pre-pass does: the view-space normal
// through Godot's best-fit normal texture, and roughness * 127/255, mirrored above 0.5 for an instance that moved this
// frame. The pre-pass's roughness has no screen-space roughness limiter: Forward+ sets it up without one. SSAO, SSIL,
// SSR and Lumina then read Track B's surfaces as they read Forward+'s.
// ============================================================================

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 12, rgba8) uniform writeonly image2D out_normal_roughness;

// Godot's best_fit_normal texture (R8, 1024x1024), sampled nearest and clamped as the scene shader does
layout(set = 0, binding = 13) uniform sampler2D u_best_fit_normal;

layout(set = 0, binding = 14, std430) buffer ShadeCounterBuffer {
    uint b_counters[];
};

// Godot's encode24 (scene_forward_clustered.glsl): the normal scaled to the length that 8-bit storage keeps closest to
// it. Decoded with normalize(x * 2.0 - 1.0).
vec3 encode24(vec3 v) {
    vec3 v_abs = abs(v);
    float max_abs = max(v_abs.z, max(v_abs.x, v_abs.y));
    vec2 tex_coord = v_abs.z < max_abs ? (v_abs.y < max_abs ? v_abs.yz : v_abs.xz) : v_abs.xy;
    tex_coord /= max_abs;
    tex_coord = tex_coord.x < tex_coord.y ? tex_coord.yx : tex_coord.xy;
    tex_coord.y /= tex_coord.x;
    float fitting_scale = texture(u_best_fit_normal, tex_coord).r;
    return v / max_abs * fitting_scale;
}

void main() {
    ivec2 pixel;
    uvec2 payload;
    if (!vis_work_pixel(pixel, payload)) {
        return;
    }

    VisSurface s = vis_surface(pixel, payload);
    vec3 view_normal = normalize(mat3(u_shade.view) * s.normal);

    vec4 encoded = vec4(encode24(view_normal) * 0.5 + 0.5, s.roughness * (127.0 / 255.0));
    if ((s.instance_flags & PRISM_INSTANCE_FLAG_DYNAMIC) != 0u) {
        encoded.w = 1.0 - encoded.w;
    }
    imageStore(out_normal_roughness, pixel, encoded);

    if ((u_shade.flags.x & PRISM_SHADE_FLAG_COUNT) != 0u) {
        atomicAdd(b_counters[PRISM_SHADE_COUNTER_RESOLVED], 1u);
    }
}
