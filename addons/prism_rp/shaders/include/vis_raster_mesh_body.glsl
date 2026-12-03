// Body of vis_raster.mesh.glsl (opaque list) and vis_raster_masked.mesh.glsl (PRISM_VIS_MASKED:
// alpha-tested list, also outputs UVs). The entry file declares #version 460,
// GL_GOOGLE_include_directive and GL_EXT_mesh_shader.
//
// One workgroup (128 threads) per visible meshlet (<= 64 vertices / 124 triangles), in rows of
// PRISM_MESH_DISPATCH_WIDTH. Dispatch with vkCmdDrawMeshTasksIndirectEXT on the list's command from
// vis_cull_meshlets. Pair with vis_raster_ms.frag.glsl / vis_raster_ms_masked.frag.glsl.

#include "visibility_common.glsl"
#ifdef PRISM_VIS_MASKED
#include "vis_shading_common.glsl"
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(triangles) out;
layout(max_vertices = 64, max_primitives = 124) out;

layout(set = 0, binding = 0, std140) uniform CullUniformBlock {
    VisibilityCullUBO u_cull;
};

layout(set = 0, binding = 1, std430) readonly buffer MeshletBuffer {
    GpuMeshlet b_meshlets[];
};

layout(set = 0, binding = 2, std430) readonly buffer InstanceBuffer {
    GpuInstance b_instances[];
};

layout(set = 0, binding = 3, std430) readonly buffer GlobalVertexPosBuffer {
    vec4 b_positions[];
};

layout(set = 0, binding = 4, std430) readonly buffer MeshletVertexIndicesBuffer {
    uint b_meshlet_vertices[];
};

layout(set = 0, binding = 5, std430) readonly buffer MeshletTrianglesBuffer {
    uint b_meshlet_triangles[];
};

layout(set = 0, binding = 6, std430) readonly buffer VisibleMeshletBuffer {
    VisibleMeshlet b_visible_meshlets[];
};

// vis_cull_meshlets's counters: [0] opaque visible count, [2] masked visible count
layout(set = 0, binding = 10, std430) readonly buffer CullCountersBuffer {
    uint b_counters[];
};

#ifdef PRISM_VIS_MASKED
layout(set = 0, binding = 7, std430) readonly buffer GlobalVertexAttrBuffer {
    GpuVertexAttributes b_attributes[];
};
#endif

// Per-primitive (instance_id, meshlet_local_id, primitive_id) for the fragment shader
layout(location = 0) perprimitiveEXT flat out uvec3 v_prim_meta[];
#ifdef PRISM_VIS_MASKED
layout(location = 1) out vec2 v_uv[];
#endif

shared vec4 s_clip_pos[PRISM_MESHLET_MAX_VERTICES];
// One bit per triangle the rasterizer gets, so each kept triangle's output slot is the count of kept ones before it:
// a compact list in the meshlet's own order, the same every frame.
shared uint s_kept[4];

// True if the rasterizer would make no fragment for the triangle: a back face, no area, or no pixel centre covered.
bool triangle_culled(vec4 p0, vec4 p1, vec4 p2, bool two_sided, bool mirrored) {
    if (p0.w > 0.0 && p1.w > 0.0 && p2.w > 0.0) {
        vec2 n0 = p0.xy / p0.w, n1 = p1.xy / p1.w, n2 = p2.xy / p2.w;
        return vis_triangle_culled(n0, n1, n2, two_sided, mirrored) ||
               vis_triangle_misses_samples(n0, n1, n2, u_cull.viewport_size);
    }
    // A corner behind the camera: the hardware clips the triangle, but its facing has to come from the homogeneous
    // determinant, which has the sign of the NDC area when every w is positive and stays right across w = 0.
    float facing = prism_det3(mat3(p0.xyw, p1.xyw, p2.xyw));
    return !two_sided && (mirrored ? facing > 0.0 : facing < 0.0);
}

void main() {
#ifdef PRISM_VIS_MASKED
    uint list = PRISM_VIS_LIST_MASKED;
    uint visible_count = b_counters[2];
#else
    uint list = PRISM_VIS_LIST_OPAQUE;
    uint visible_count = b_counters[0];
#endif
    uint slot = gl_WorkGroupID.y * PRISM_MESH_DISPATCH_WIDTH + gl_WorkGroupID.x;
    if (slot >= min(visible_count, u_cull.max_visible_meshlets)) {
        SetMeshOutputsEXT(0u, 0u); // a spare workgroup in the last row
        return;
    }
    uint vis_index = list * u_cull.max_visible_meshlets + slot;
    uint tid = gl_LocalInvocationID.x;

    VisibleMeshlet vis = b_visible_meshlets[vis_index];
    GpuInstance inst   = b_instances[vis.instance_id];
    GpuMeshlet m       = b_meshlets[inst.meshlet_offset + vis.meshlet_local_id];

    uint vert_count = min(m.vertex_count, PRISM_MESHLET_MAX_VERTICES);
    uint prim_count = min(m.triangle_count, PRISM_MESHLET_MAX_TRIANGLES);

    // 1. Transform the meshlet's unique vertices to clip space
    uint global_vert_idx = 0u;
    vec4 clip_pos = vec4(0.0);
    if (tid < vert_count) {
        global_vert_idx = inst.vertex_base + b_meshlet_vertices[m.vertex_offset + tid];
        clip_pos = u_cull.view_proj * (inst.world_from_local * vec4(b_positions[global_vert_idx].xyz, 1.0));
        s_clip_pos[tid] = clip_pos;
    }
    if (tid < 4u) {
        s_kept[tid] = 0u;
    }
    barrier();

    // 2. Mark the triangles the rasterizer would make fragments for
    uvec3 idx = uvec3(0u);
    bool kept = false;
    if (tid < prim_count) {
        uint packed_tri = b_meshlet_triangles[m.triangle_offset + tid];
        idx = uvec3(packed_tri & 0xFFu, (packed_tri >> 8u) & 0xFFu, (packed_tri >> 16u) & 0xFFu);
        bool two_sided = (inst.flags & PRISM_INSTANCE_FLAG_TWO_SIDED) != 0u;
        bool mirrored  = prism_det3(mat3(inst.world_from_local)) < 0.0;
        kept = !triangle_culled(s_clip_pos[idx.x], s_clip_pos[idx.y], s_clip_pos[idx.z], two_sided, mirrored);
        if (kept) {
            atomicOr(s_kept[tid >> 5u], 1u << (tid & 31u));
        }
    }
    barrier();

    // 3. Emit the vertices and only the kept triangles. Each keeps its index in the meshlet as its primitive id,
    // which is what shading rebuilds the triangle from.
    uint kept_count = uint(bitCount(s_kept[0]) + bitCount(s_kept[1]) + bitCount(s_kept[2]) + bitCount(s_kept[3]));
    SetMeshOutputsEXT(vert_count, kept_count);
    if (tid < vert_count) {
        gl_MeshVerticesEXT[tid].gl_Position = clip_pos;
#ifdef PRISM_VIS_MASKED
        v_uv[tid] = b_attributes[global_vert_idx].uv.xy;
#endif
    }
    if (kept) {
        uint word = tid >> 5u;
        uint out_index = uint(bitCount(s_kept[word] & ((1u << (tid & 31u)) - 1u)));
        for (uint w = 0u; w < word; ++w) {
            out_index += uint(bitCount(s_kept[w]));
        }
        gl_PrimitiveTriangleIndicesEXT[out_index] = idx;
        v_prim_meta[out_index] = uvec3(vis.instance_id, vis.meshlet_local_id, tid);
    }
}
