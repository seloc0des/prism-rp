#ifndef PRISM_VIS_SURFACE_GLSL
#define PRISM_VIS_SURFACE_GLSL

#include "vis_shading_common.glsl"

// ============================================================================
// Prism RP — Track B surface reconstruction, shared by vis_resolve_normal_roughness and vis_shade_materials
// Both run on vis_tile_classify's work items, dispatched indirectly on ShadeDispatch as
// (PRISM_SHADE_DISPATCH_WIDTH, rows, 1): each 8x8 workgroup handles the pixels of one material bin in one 8x8 tile,
// so a wave runs one material's code and textures. Bindings 0-11 are this file's; a pass adds its own from 12.
// Enable GL_EXT_nonuniform_qualifier before including it.
// ============================================================================

layout(set = 0, binding = 0, std140) uniform ShadeUniformBlock {
    VisibilityShadeUBO u_shade;
};

layout(set = 0, binding = 1) uniform usampler2D u_vis_buffer;

layout(set = 0, binding = 2, std430) readonly buffer MeshletBuffer {
    GpuMeshlet b_meshlets[];
};

layout(set = 0, binding = 3, std430) readonly buffer InstanceBuffer {
    GpuInstance b_instances[];
};

layout(set = 0, binding = 4, std430) readonly buffer GlobalVertexPosBuffer {
    vec4 b_positions[];
};

layout(set = 0, binding = 5, std430) readonly buffer GlobalVertexAttrBuffer {
    GpuVertexAttributes b_attributes[];
};

layout(set = 0, binding = 6, std430) readonly buffer MeshletVertexIndicesBuffer {
    uint b_meshlet_vertices[];
};

layout(set = 0, binding = 7, std430) readonly buffer MeshletTrianglesBuffer {
    uint b_meshlet_triangles[];
};

layout(set = 0, binding = 8, std430) readonly buffer MaterialBuffer {
    GpuPbrMaterial b_materials[];
};

// Bindless material textures (albedo and emissive through sRGB views)
layout(set = 0, binding = 9) uniform sampler2D u_textures[PRISM_MAX_MATERIAL_TEXTURES];

layout(set = 0, binding = 10, std430) readonly buffer MaterialWorkBuffer {
    MaterialTileWorkItem b_work_items[];
};

layout(set = 0, binding = 11, std430) readonly buffer ShadeDispatchBuffer {
    ShadeDispatch b_dispatch;
};

struct VisSurface {
    uint  instance_flags;
    uint  material_flags;
    vec3  world_pos;
    vec3  prev_world_pos;  // the same point under last frame's transform
    vec3  view_dir;        // unit vector from the surface toward the eye
    vec3  normal;          // world space, after the two-sided flip and the normal map
    vec4  albedo;
    vec3  emissive;
    float roughness;
    float metallic;
    float ao;
};

// This invocation's pixel and payload. False when the work item or the pixel is out of range, the pixel is empty, or
// it belongs to another material bin.
bool vis_work_pixel(out ivec2 pixel, out uvec2 payload) {
    pixel = ivec2(0);
    payload = uvec2(PRISM_VIS_PAYLOAD_EMPTY);
    uint work_idx = gl_WorkGroupID.y * PRISM_SHADE_DISPATCH_WIDTH + gl_WorkGroupID.x;
    if (work_idx >= min(b_dispatch.work_item_count, u_shade.viewport_and_limits.w)) {
        return false;
    }

    MaterialTileWorkItem work = b_work_items[work_idx];
    ivec2 tile_origin = ivec2(
        int(work.packed_tile_xy & 0xFFFFu) * int(PRISM_VIS_TILE_SIZE),
        int((work.packed_tile_xy >> 16u) & 0xFFFFu) * int(PRISM_VIS_TILE_SIZE)
    );
    pixel = tile_origin + ivec2(gl_LocalInvocationID.xy);
    if (pixel.x >= int(u_shade.viewport_and_limits.x) || pixel.y >= int(u_shade.viewport_and_limits.y)) {
        return false;
    }

    payload = texelFetch(u_vis_buffer, pixel, 0).rg;
    if (vis_payload_is_empty(payload)) {
        return false;
    }
    return min(b_instances[payload.x].material_id, PRISM_MAX_TILE_MATERIALS - 1u) == work.material_id;
}

// The surface under a pixel, as Godot's scene shader sees it for a StandardMaterial3D that GpuPbrMaterial holds.
VisSurface vis_surface(ivec2 pixel, uvec2 payload) {
    uint instance_id;
    uint meshlet_local_id;
    uint primitive_id;
    bool alpha_tested;
    unpack_visibility_payload(payload, instance_id, meshlet_local_id, primitive_id, alpha_tested);

    GpuInstance inst   = b_instances[instance_id];
    GpuPbrMaterial mat = b_materials[inst.material_id];
    GpuMeshlet m       = b_meshlets[inst.meshlet_offset + meshlet_local_id];

    // 1. The triangle's corners
    uint packed_tri = b_meshlet_triangles[m.triangle_offset + primitive_id];
    uint g0 = inst.vertex_base + b_meshlet_vertices[m.vertex_offset + ( packed_tri         & 0xFFu)];
    uint g1 = inst.vertex_base + b_meshlet_vertices[m.vertex_offset + ((packed_tri >>  8u) & 0xFFu)];
    uint g2 = inst.vertex_base + b_meshlet_vertices[m.vertex_offset + ((packed_tri >> 16u) & 0xFFu)];

    vec3 p0_local = b_positions[g0].xyz;
    vec3 p1_local = b_positions[g1].xyz;
    vec3 p2_local = b_positions[g2].xyz;

    vec3 p0_world = (inst.world_from_local * vec4(p0_local, 1.0)).xyz;
    vec3 p1_world = (inst.world_from_local * vec4(p1_local, 1.0)).xyz;
    vec3 p2_world = (inst.world_from_local * vec4(p2_local, 1.0)).xyz;

    vec4 clip0 = u_shade.view_proj * vec4(p0_world, 1.0);
    vec4 clip1 = u_shade.view_proj * vec4(p1_world, 1.0);
    vec4 clip2 = u_shade.view_proj * vec4(p2_world, 1.0);

    // 2. Perspective-correct barycentrics and their screen-space derivatives
    vec2 inv_vp    = 1.0 / vec2(u_shade.viewport_and_limits.xy);
    vec2 pixel_ndc = (vec2(pixel) + 0.5) * inv_vp * 2.0 - 1.0;

    vec3 bary;
    vec3 ddx_bary;
    vec3 ddy_bary;
    compute_barycentric_gradients(clip0, clip1, clip2, pixel_ndc, inv_vp, bary, ddx_bary, ddy_bary); // edge-on: centroid, zero gradients

    // 3. Interpolated attributes and UV gradients
    GpuVertexAttributes a0 = b_attributes[g0];
    GpuVertexAttributes a1 = b_attributes[g1];
    GpuVertexAttributes a2 = b_attributes[g2];

    vec2 uv     = a0.uv.xy * bary.x     + a1.uv.xy * bary.y     + a2.uv.xy * bary.z;
    vec2 ddx_uv = a0.uv.xy * ddx_bary.x + a1.uv.xy * ddx_bary.y + a2.uv.xy * ddx_bary.z;
    vec2 ddy_uv = a0.uv.xy * ddy_bary.x + a1.uv.xy * ddy_bary.y + a2.uv.xy * ddy_bary.z;

    VisSurface s;
    s.instance_flags = inst.flags;
    s.material_flags = mat.flags;
    s.world_pos      = p0_world * bary.x + p1_world * bary.y + p2_world * bary.z;
    vec3 local_pos   = p0_local * bary.x + p1_local * bary.y + p2_local * bary.z;
    s.prev_world_pos = (inst.prev_world_from_local * vec4(local_pos, 1.0)).xyz;

    // An orthographic view looks along the camera's -Z everywhere.
    vec3 camera_back = vec3(u_shade.view[0][2], u_shade.view[1][2], u_shade.view[2][2]);
    s.view_dir = (u_shade.flags.x & PRISM_SHADE_FLAG_ORTHOGONAL) != 0u ? camera_back : normalize(u_shade.camera_pos.xyz - s.world_pos);

    // 4. Material textures, sampled with the analytic gradients
    s.albedo = mat.base_color_factor;
    if (mat.tex_indices.x != PRISM_INVALID_TEX_INDEX) {
        s.albedo *= textureGrad(u_textures[nonuniformEXT(mat.tex_indices.x)], uv, ddx_uv, ddy_uv);
    }

    s.roughness = mat.emissive_and_roughness.a;
    s.metallic  = mat.metallic_ao_alpha.x;
    s.ao        = 1.0;
    if (mat.tex_indices.z != PRISM_INVALID_TEX_INDEX) {
        vec4 orm = textureGrad(u_textures[nonuniformEXT(mat.tex_indices.z)], uv, ddx_uv, ddy_uv);
        s.ao        = mix(1.0, orm.r, mat.metallic_ao_alpha.y);
        s.roughness *= orm.g;
        s.metallic  *= orm.b;
    }

    s.emissive = mat.emissive_and_roughness.rgb;
    if (mat.tex_indices.w != PRISM_INVALID_TEX_INDEX) {
        s.emissive *= textureGrad(u_textures[nonuniformEXT(mat.tex_indices.w)], uv, ddx_uv, ddy_uv).rgb;
    }

    // 5. Shading frame, built as Godot's vertex shader builds it: each corner's normal, tangent and binormal through
    //    the normal matrix and normalized, then interpolated without normalizing (MikkTSpace). Facing is the
    //    clip-space winding alone, as gl_FrontFacing is in Forward+: a mirrored instance only swaps which faces it
    //    culls, so on a mirrored two-sided mesh Godot flips the normal of the face that points out, and so does this.
    mat3 M3 = mat3(inst.world_from_local);
    mat3 NM = prism_normal_matrix(M3);
    float facing = prism_det3(mat3(clip0.xyw, clip1.xyw, clip2.xyw));
    bool front_facing = facing >= 0.0;

    vec3 N = normalize(NM * a0.normal.xyz) * bary.x + normalize(NM * a1.normal.xyz) * bary.y + normalize(NM * a2.normal.xyz) * bary.z;
    // Godot flips the normal of a two-sided material's back face, and leaves the tangent frame as it is.
    if ((mat.flags & PRISM_MAT_FLAG_DOUBLE_SIDED) != 0u && !front_facing) {
        N = -N;
    }

    if (mat.tex_indices.y != PRISM_INVALID_TEX_INDEX) {
        vec3 T = normalize(NM * a0.tangent.xyz) * bary.x + normalize(NM * a1.tangent.xyz) * bary.y + normalize(NM * a2.tangent.xyz) * bary.z;
        vec3 B = normalize(NM * (cross(a0.normal.xyz, a0.tangent.xyz) * a0.tangent.w)) * bary.x +
                 normalize(NM * (cross(a1.normal.xyz, a1.tangent.xyz) * a1.tangent.w)) * bary.y +
                 normalize(NM * (cross(a2.normal.xyz, a2.tangent.xyz) * a2.tangent.w)) * bary.z;

        // Godot's decode: rebuild Z from XY (the texture may be RG-packed), then blend by the normal map depth.
        vec2 map_xy = textureGrad(u_textures[nonuniformEXT(mat.tex_indices.y)], uv, ddx_uv, ddy_uv).xy * 2.0 - 1.0;
        vec3 map_n  = vec3(map_xy, sqrt(max(0.0, 1.0 - dot(map_xy, map_xy))));
        N = mix(N, T * map_n.x + B * map_n.y + N * map_n.z, mat.metallic_ao_alpha.w);
    }
    s.normal = normalize(N);

    s.roughness = clamp(s.roughness, 0.0, 1.0);
    s.metallic  = clamp(s.metallic, 0.0, 1.0);
    return s;
}

#endif // PRISM_VIS_SURFACE_GLSL
