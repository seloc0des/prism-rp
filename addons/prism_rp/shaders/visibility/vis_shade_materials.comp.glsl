#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

#include "vis_surface.glsl"

// ============================================================================
// Prism RP — Track B placeholder material shading
// Runs after Forward+'s opaque pass, on vis_tile_classify's work items (see vis_surface.glsl), and writes Forward+'s
// colour and velocity buffers for the pixels Track B drew. The lighting is a placeholder until Gate 4's: one
// unshadowed directional light through Godot's Burley diffuse and Schlick-GGX specular, flat ambient and emission,
// then Godot's fog (exponential or depth, height fog, sun scatter) and volumetric fog, blended as Forward+ blends them.
// The velocity is Godot's: prev_uv - curr_uv with each frame's TAA jitter removed.
// ============================================================================

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

// Linear Rec.709 HDR colour (Forward+'s internal texture) and motion vectors (RG16F)
layout(set = 0, binding = 12, rgba16f) uniform writeonly image2D out_color;
layout(set = 0, binding = 13, rg16f)   uniform writeonly image2D out_velocity;

layout(set = 0, binding = 14, std430) buffer ShadeCounterBuffer {
    uint b_counters[];
};

// Godot's volumetric fog froxels: rgb = in-scattered light, a = transmittance
layout(set = 0, binding = 15) uniform sampler3D u_volumetric_fog;

const float PI = 3.14159265359;

float schlick_fresnel(float u) {
    float m = 1.0 - u;
    float m2 = m * m;
    return m2 * m2 * m;
}

// Godot's D_GGX and V_GGX (scene_forward_lights_inc.glsl), alpha = roughness^2
float d_ggx(float n_dot_h, float alpha) {
    float a = n_dot_h * alpha;
    float k = alpha / (1.0 - n_dot_h * n_dot_h + a * a);
    return k * k * (1.0 / PI);
}

float v_ggx(float n_dot_l, float n_dot_v, float alpha) {
    return 0.5 / mix(2.0 * n_dot_l * n_dot_v, n_dot_l + n_dot_v, alpha);
}

// The directional light as Godot's light_compute adds it for DIFFUSE_BURLEY and SPECULAR_SCHLICK_GGX, without
// shadows or energy compensation.
void sun_light(VisSurface s, vec3 f0, inout vec3 diffuse_light, inout vec3 specular_light) {
    vec3 N = s.normal;
    vec3 V = s.view_dir;
    vec3 L = u_shade.sun_dir_and_energy.xyz;
    vec3 light_color = u_shade.sun_color_and_specular.rgb * u_shade.sun_dir_and_energy.w;

    float n_dot_l = dot(N, L);
    float c_n_dot_l = max(n_dot_l, 0.0);
    float c_n_dot_v = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    float c_l_dot_h = clamp(dot(L, H), 0.0, 1.0);
    float c_n_dot_h = clamp(dot(N, H), 0.0, 1.0);

    float fd90_minus_1 = 2.0 * c_l_dot_h * c_l_dot_h * s.roughness - 0.5;
    float fd_v = 1.0 + fd90_minus_1 * schlick_fresnel(c_n_dot_v);
    float fd_l = 1.0 + fd90_minus_1 * schlick_fresnel(c_n_dot_l);
    diffuse_light += light_color * ((1.0 / PI) * fd_v * fd_l * c_n_dot_l);

    float alpha_ggx = s.roughness * s.roughness;
    float D = d_ggx(c_n_dot_h, alpha_ggx);
    float G = v_ggx(c_n_dot_l, c_n_dot_v, alpha_ggx);
    float f90 = clamp(dot(f0, vec3(50.0 * 0.33)), s.metallic, 1.0);
    vec3 F = f0 + (f90 - f0) * schlick_fresnel(c_l_dot_h);
    specular_light += c_n_dot_l * D * F * G * light_color * u_shade.sun_color_and_specular.a;
}

// Godot's fog_process, without aerial perspective: rgb = fog colour, a = fog amount.
vec4 fog_process(vec3 world_pos) {
    vec3 to_surface = world_pos - u_shade.camera_pos.xyz;
    float dist = length(to_surface);
    vec3 fog_color = u_shade.fog_color_and_density.rgb;

    float sun_scatter = u_shade.fog_params.y;
    if (sun_scatter > 0.001 && (u_shade.flags.x & PRISM_SHADE_FLAG_SUN) != 0u) {
        vec3 light_color = u_shade.sun_color_and_specular.rgb * u_shade.sun_dir_and_energy.w;
        float light_amount = pow(max(dot(to_surface / max(dist, 1e-6), u_shade.sun_dir_and_energy.xyz), 0.0), 8.0);
        fog_color += light_color * light_amount * sun_scatter;
    }

    float density = u_shade.fog_color_and_density.a;
    float fog_amount;
    if ((u_shade.flags.x & PRISM_SHADE_FLAG_DEPTH_FOG) != 0u) {
        float fog_z = smoothstep(u_shade.fog_height_and_depth.z, u_shade.fog_height_and_depth.w, dist);
        fog_amount = pow(fog_z, u_shade.fog_params.x) * density;
    } else {
        fog_amount = 1.0 - exp(min(0.0, -dist * density));
    }

    float height_density = u_shade.fog_height_and_depth.y;
    if (abs(height_density) >= 0.0001) {
        float y_dist = world_pos.y - u_shade.fog_height_and_depth.x;
        fog_amount = max(1.0 - exp(min(0.0, y_dist * height_density)), fog_amount);
    }
    return vec4(fog_color, fog_amount);
}

// The fog Forward+ composites over an opaque surface: rgb = premultiplied fog light, a = transmittance.
vec4 surface_fog(ivec2 pixel, vec3 world_pos) {
    vec4 fog = vec4(0.0, 0.0, 0.0, 1.0);
    bool fixed_fog = (u_shade.flags.x & PRISM_SHADE_FLAG_FOG) != 0u;
    bool legacy = (u_shade.flags.x & PRISM_SHADE_FLAG_FOG_LEGACY_BLENDING) != 0u;
    if (fixed_fog) {
        fog = fog_process(world_pos);
        fog.rgb *= fog.a;
        fog.a = 1.0 - fog.a;
    }

    if ((u_shade.flags.x & PRISM_SHADE_FLAG_VOLUMETRIC_FOG) != 0u) {
        vec2 screen_uv = (vec2(pixel) + 0.5) / vec2(u_shade.viewport_and_limits.xy);
        float view_depth = -(u_shade.view * vec4(world_pos, 1.0)).z;
        vec3 fog_pos = vec3(screen_uv, view_depth * u_shade.fog_params.z);
        vec4 volumetric = vec4(0.0, 0.0, 0.0, 1.0);
        if (fog_pos.z >= 0.0) {
            if (fog_pos.z < 1.0) {
                fog_pos.z = pow(fog_pos.z, u_shade.fog_params.w);
            }
            volumetric = texture(u_volumetric_fog, fog_pos);
        }

        vec4 res;
        if (fixed_fog) {
            if (legacy) {
                res.a = mix(0.0, fog.a, volumetric.a);
                res.rgb = mix(volumetric.rgb, fog.rgb, volumetric.a);
            } else {
                res.a = fog.a * volumetric.a;
                res.rgb = fog.rgb * volumetric.a + volumetric.rgb;
            }
        } else {
            res = volumetric;
            if (legacy) {
                res.rgb *= 1.0 - res.a;
            }
        }
        fog = res;
    }
    return fog;
}

void main() {
    ivec2 pixel;
    uvec2 payload;
    if (!vis_work_pixel(pixel, payload)) {
        return;
    }

    VisSurface s = vis_surface(pixel, payload);

    vec3 color;
    if ((s.material_flags & PRISM_MAT_FLAG_UNSHADED) != 0u) {
        color = s.albedo.rgb;
    } else {
        // Godot's F0 for its default specular of 0.5
        vec3 f0 = mix(vec3(0.04), s.albedo.rgb, s.metallic);
        vec3 diffuse_light = vec3(0.0);
        vec3 specular_light = vec3(0.0);
        if ((u_shade.flags.x & PRISM_SHADE_FLAG_SUN) != 0u) {
            sun_light(s, f0, diffuse_light, specular_light);
        }
        vec3 ambient_light = u_shade.ambient_and_emission.rgb * s.ao * s.albedo.rgb;
        diffuse_light *= s.albedo.rgb;
        vec3 emission = s.emissive * u_shade.ambient_and_emission.a;
        color = emission + (ambient_light + diffuse_light) * (1.0 - s.metallic) + specular_light;
    }

    vec4 fog = surface_fog(pixel, s.world_pos);
    color = color * fog.a + fog.rgb;
    float alpha = (u_shade.flags.x & PRISM_SHADE_FLAG_OPAQUE_ALPHA) != 0u ? 1.0 : 0.0;
    imageStore(out_color, pixel, vec4(color, alpha));

    if ((u_shade.flags.x & PRISM_SHADE_FLAG_MOTION_VECTORS) != 0u) {
        vec4 curr_clip = u_shade.view_proj * vec4(s.world_pos, 1.0);
        vec4 prev_clip = u_shade.prev_view_proj * vec4(s.prev_world_pos, 1.0);
        vec2 curr_ndc = curr_clip.xy / curr_clip.w - u_shade.taa_jitter.xy;
        vec2 prev_ndc = prev_clip.xy / prev_clip.w - u_shade.taa_jitter.zw;
        imageStore(out_velocity, pixel, vec4((prev_ndc - curr_ndc) * 0.5, 0.0, 0.0));
    }

    if ((u_shade.flags.x & PRISM_SHADE_FLAG_COUNT) != 0u) {
        atomicAdd(b_counters[PRISM_SHADE_COUNTER_SHADED], 1u);
    }
}
