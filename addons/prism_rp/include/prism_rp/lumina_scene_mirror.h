#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <godot_cpp/classes/object.hpp>
#include <godot_cpp/classes/rd_acceleration_structure_instance.hpp>
#include <godot_cpp/classes/rd_uniform.hpp>
#include <godot_cpp/classes/rendering_device.hpp>
#include <godot_cpp/variant/rid.hpp>
#include <godot_cpp/variant/string_name.hpp>
#include <godot_cpp/variant/transform3d.hpp>
#include <godot_cpp/variant/typed_array.hpp>

namespace godot {
class Light3D;
class Material;
class Mesh;
class MeshInstance3D;
class MultiMeshInstance3D;
class Node;
class World3D;
} // namespace godot

namespace prism {

// Lumina's copy of the scene for ray queries. Needs SUPPORTS_RAY_QUERY, so the custom Godot build.
//
// Main thread, at frame_pre_draw: follows the scene tree's MeshInstance3D, MultiMeshInstance3D and light nodes, reads
// each new mesh's triangles once, and gathers every instance's transform, mask and materials and every light that
// lights GI. Each MultiMesh instance is a TLAS instance of its own, sharing the mesh's BLAS; its instance colour
// multiplies the vertex colour, as Godot's shaders do.
// Render thread, queued ahead of that frame's draw: uploads new meshes into pooled buffers, builds one BLAS per mesh
// (one geometry per surface), rebuilds the TLAS and rewrites the instance, material and light tables. Lumina's
// passes bind the result as one uniform set, laid out as lumina_scene_common.glsl declares it.
//
// Skinned and blend-shape meshes (an ArrayMesh with bones or blend shapes) are read once like any other, in their rest
// pose. Each MeshInstance3D drawing one also gets a copy of its own in the pools. The first time a pass asks for the
// scene in a frame, after Godot's skinning pass has run for that frame's draw, the mirror asks Godot (patch 0010's
// RenderingServer.instance_get_deformed_surface_*) for the vertices it wrote, copies the instances whose pose changed
// into their copies (lumina_scene_deform.comp.glsl), rebuilds their BLASes (built for speed of building) and then the
// TLAS. An instance stays on the shared rest-pose BLAS until Godot first deforms it.
//
// The mirror idles until a pass asks for the scene (scene_uniform_set()) and releases everything once nothing has
// asked for kIdleFramesBeforeRelease frames, so stock Godot and scenes without ray-query passes pay nothing.
//
// Not mirrored yet: CSG, particles, ImmediateMesh and other Mesh types that are neither ArrayMesh nor PrimitiveMesh,
// and surfaces with alpha-blended materials (in the TLAS, but never hit); MultiMeshes with 2D transforms, and
// MultiMesh custom data; AreaLight3D, and lights past kMaxLights. Only the main viewport's World3D (the edited
// scene's in the editor). Under the Separate rendering thread model, reading each MultiMesh waits for the render
// thread once a frame.
// Godot skins only what it draws, in a camera or a shadow, so a deformed instance off screen keeps the last pose
// Godot drew it in, and one Godot has never drawn stays in its rest pose. Only the first viewport to ask in a frame
// brings poses up to date: an instance seen only in a later viewport gets its new pose a frame late. A deforming
// mesh with compressed vertex attributes stays in its rest pose (Godot's importers never compress one). Without
// patch 0010, skinned and blend-shape meshes are left out.
// Lights and emission are read as Godot's non-physical light units define them, without a light's distance fade,
// its cull mask, or the camera's exposure normalization. A mesh's first surface decides which side of every surface
// faces the front, so a later surface with another cull mode is seen from the wrong side (and Lumina's world cache
// counts its drawn side as blocked).
class LuminaSceneMirror : public godot::Object {
    GDCLASS(LuminaSceneMirror, godot::Object)

public:
    // Shared with lumina_scene_common.glsl.
    static constexpr uint32_t kMaxTextures = 1024;
    static constexpr uint32_t kMaxLights = 64;
    static constexpr uint32_t kMaskCamera = 0x01;   // seen by the camera
    static constexpr uint32_t kMaskShadow = 0x02;   // casts shadows
    static constexpr uint32_t kMaterialAlphaTest = 1u;
    static constexpr uint32_t kMaterialSkip = 2u;    // alpha-blended: rays pass through
    static constexpr uint32_t kMaterialVertexColor = 4u;
    static constexpr uint32_t kMaterialVertexColorSrgb = 8u;
    static constexpr uint32_t kMaterialEmissionMultiply = 16u;   // Godot's Multiply emission operator; else Add
    static constexpr uint32_t kMaterialDoubleSided = 32u;        // cull disabled: both sides are surfaces
    static constexpr uint32_t kLightDirectional = 0;
    static constexpr uint32_t kLightOmni = 1;
    static constexpr uint32_t kLightSpot = 2;

    static LuminaSceneMirror *get_singleton();
    static void set_singleton(LuminaSceneMirror *p_mirror);

    void connect_frame_hook();
    void disconnect_frame_hook();

    // Render thread. Asks for the scene this frame and returns its uniform set for p_shader, as set 1 in the layout
    // lumina_scene_common.glsl declares, or an invalid RID until the first frame's scene is on the GPU. The mirror
    // owns the set and frees it whenever its resources change.
    godot::RID scene_uniform_set(const godot::RID &p_shader);

protected:
    static void _bind_methods() {}

private:
    static constexpr uint32_t kIdleFramesBeforeRelease = 120;
    static constexpr uint32_t kUnusedFramesBeforeDrop = 120;
    static constexpr uint32_t kAttributeWords = 4;   // uv.x, uv.y, rgba8 colour, octahedral snorm16x2 normal
    static constexpr uint32_t kHalfWhite = 0x3C003C00u;   // packHalf2x16(1.0, 1.0)
    static constexpr uint32_t kCopyIdBase = 0x80000000u;  // render-thread ids of deformed copies; mesh ids stay below

    // Matches LuminaMaterial in lumina_scene_common.glsl.
    struct MaterialRecord {
        float albedo[4] = { 1.0f, 1.0f, 1.0f, 1.0f };        // linear rgb, alpha
        float uv_transform[4] = { 1.0f, 1.0f, 0.0f, 0.0f };  // uv1 scale.xy, offset.xy
        float emission[4] = { 0.0f, 0.0f, 0.0f, 0.0f };      // linear rgb, energy (0: emission off)
        uint32_t albedo_texture = 0;                         // slot in the texture array, 0 = none
        uint32_t flags = 0;
        float alpha_scissor = 0.5f;
        uint32_t emission_texture = 0;                       // slot in the texture array, 0 = none
    };
    static_assert(sizeof(MaterialRecord) == 64);

    // Matches LuminaLight.
    struct LightRecord {
        float position[4] = { 0.0f, 0.0f, 0.0f, 1.0f };    // world xyz, 1 / range
        float direction[4] = { 0.0f, -1.0f, 0.0f, 1.0f };  // unit direction it shines in, distance attenuation exponent
        float color[4] = { 0.0f, 0.0f, 0.0f, 0.0f };       // linear rgb x energy x indirect energy
        float spot[4] = { 0.0f, 1.0f, 0.0f, 0.0f };        // cos(spot angle), 1 / spot angle attenuation
        uint32_t info[4] = { 0, 0, 0, 0 };                 // kLight*, casts shadows
    };
    static_assert(sizeof(LightRecord) == 80);

    // Matches LuminaSurface.
    struct SurfaceRecord {
        uint32_t corner_base = 0;     // first triangle corner in the position and index pools
        uint32_t vertex_base = 0;     // first vertex in the attribute pool
        uint32_t triangle_count = 0;
        uint32_t material_slot = 0;   // the mesh surface this geometry came from
    };
    static_assert(sizeof(SurfaceRecord) == 16);

    // Matches LuminaInstance.
    struct InstanceRecord {
        uint32_t surface_base = 0;
        uint32_t material_base = 0;
        uint32_t color_rg = kHalfWhite;   // the MultiMesh instance colour as packHalf2x16 pairs; white otherwise
        uint32_t color_ba = kHalfWhite;
    };
    static_assert(sizeof(InstanceRecord) == 16);

    // Where a surface's normal sits in Godot's deformed vertex buffer, after the positions (three floats per vertex).
    struct DeformLayout {
        uint32_t normal_stride = 0;   // words of normal and tangent per vertex
        bool has_normal = false;      // the first of those words is the normal
    };

    // Matches lumina_scene_deform.comp.glsl's push constants: one surface of a deformed instance.
    struct DeformPushConstants {
        uint32_t src_corner_base = 0;
        uint32_t dst_corner_base = 0;
        uint32_t corner_count = 0;
        uint32_t src_vertex_base = 0;
        uint32_t dst_vertex_base = 0;
        uint32_t vertex_count = 0;
        uint32_t normal_offset = 0;   // in words of Godot's deformed buffer
        uint32_t normal_stride = 0;   // words per vertex
        uint32_t flags = 0;           // kDeform*
        uint32_t pad[3] = { 0, 0, 0 };
    };
    static_assert(sizeof(DeformPushConstants) == 48);
    static constexpr uint32_t kDeformFromGodot = 1u;   // DEFORM_FROM_GODOT
    static constexpr uint32_t kDeformHasNormal = 2u;   // DEFORM_HAS_NORMAL

    // One triangle surface of a mesh, read on the main thread.
    struct SurfaceGeometry {
        uint32_t material_slot = 0;
        DeformLayout deform;
        std::vector<float> corners;        // xyz per triangle corner, model space (Godot winding)
        std::vector<uint32_t> indices;     // per corner, into this surface's vertices
        std::vector<uint32_t> attributes;  // kAttributeWords per vertex
    };

    struct MeshUpload {
        uint32_t mesh_id = 0;
        std::vector<SurfaceGeometry> surfaces;
    };

    struct FrameMaterial {
        MaterialRecord record;
        godot::RID albedo_texture;     // RenderingServer textures; their RD textures are looked up on the render thread
        godot::RID emission_texture;
    };

    struct FrameInstance {
        uint32_t mesh_id = 0;
        godot::RID deformed;         // a deforming mesh's RenderingServer instance, which Godot skins; else invalid
        godot::Transform3D transform;
        uint32_t material_base = 0;
        uint32_t mask = 0;
        uint32_t flags = 0;          // RenderingDevice::AccelerationStructureInstanceFlagBits
        uint32_t color_rg = kHalfWhite;
        uint32_t color_ba = kHalfWhite;

        bool operator==(const FrameInstance &) const = default;
    };

    struct FrameState {
        std::vector<FrameInstance> instances;
        std::vector<uint32_t> instance_materials;   // per instance, one per mesh surface
        std::vector<FrameMaterial> materials;
        std::vector<LightRecord> lights;
    };

    // Main thread -> render thread, under pending_mutex. Uploads and removals accumulate until the render thread
    // takes them; the frame state is replaced each frame.
    struct Pending {
        std::vector<MeshUpload> uploads;
        std::vector<uint32_t> removals;
        FrameState frame;
        bool has_frame = false;
        bool release = false;
    };

    // Main thread.
    struct MainMesh {
        uint32_t mesh_id = 0;          // 0: not on the GPU
        uint32_t last_used_frame = 0;
        uint32_t surface_count = 0;
        bool mirrorable = true;        // false: no triangles (re-checked when it changes)
        bool deforms = false;          // skinned or blend shapes, in a layout the deform pass reads
        bool dirty = false;            // its "changed" signal fired: read it again
    };

    // Render thread.
    struct GeometryRange {
        uint32_t corner_offset = 0;   // within the mesh's corner range
        uint32_t vertex_offset = 0;   // within the mesh's vertex range
        uint32_t triangle_count = 0;
        uint32_t vertex_count = 0;
        uint32_t material_slot = 0;   // the Godot surface it came from
        DeformLayout deform;
    };

    struct TextureSlot {
        int64_t rs_texture = 0;   // RenderingServer texture id; 0: the slot is free
        godot::RID rd_texture;
        uint32_t last_used_frame = 0;
    };

    struct RenderMesh {
        godot::RID blas;               // a deformed instance's copy has none until its first pose
        bool deformed_copy = false;    // rebuilt on every pose change, so built for speed of building
        bool posed = false;            // a deformed copy holds a pose Godot wrote (its pool ranges are garbage before)
        uint32_t corner_base = 0;
        uint32_t corner_count = 0;
        uint32_t vertex_base = 0;
        uint32_t vertex_count = 0;
        uint32_t surface_base = 0;
        std::vector<GeometryRange> geometries;
    };

    // A MeshInstance3D drawing a deforming mesh, keyed by its RenderingServer instance.
    struct DeformedInstance {
        godot::RID instance;
        uint32_t source_mesh_id = 0;     // the shared mesh its copy was made from
        uint32_t copy_id = 0;            // its RenderMesh, in the pools from the frame it was first seen
        uint32_t last_used_frame = 0;
        std::vector<uint64_t> versions;  // per geometry, Godot's deform version last copied; 0: none yet
    };

    // One surface's copy in the frame's deform list.
    struct DeformDispatch {
        godot::RID set;
        DeformPushConstants push;
        uint32_t groups = 0;
    };

    // A growable GPU buffer that meshes are appended to. Removed meshes leave holes until the next repack.
    struct Pool {
        godot::RID buffer;
        uint32_t capacity = 0;   // elements
        uint32_t used = 0;
    };

    void _log(const godot::String &p_message) const;
    void _on_frame_pre_draw();
    void _on_node_added(godot::Node *p_node);
    void _on_node_removed(godot::Node *p_node);
    void _on_mesh_changed(uint64_t p_mesh_object_id);
    void _start_tracking();
    void _stop_tracking();
    void _gather_frame();
    void _gather_instance(godot::MeshInstance3D *p_instance, godot::World3D *p_world, FrameState &r_frame,
            std::unordered_map<uint64_t, uint32_t> &r_material_seen);
    void _gather_multimesh(godot::MultiMeshInstance3D *p_node, godot::World3D *p_world, FrameState &r_frame,
            std::unordered_map<uint64_t, uint32_t> &r_material_seen);
    static FrameInstance _frame_instance(const MainMesh &p_mesh, const std::vector<godot::Ref<godot::Material>> &p_materials,
            uint32_t p_mask, FrameState &r_frame, std::unordered_map<uint64_t, uint32_t> &r_material_seen);
    static void _gather_light(godot::Light3D *p_light, godot::World3D *p_world, FrameState &r_frame);
    [[nodiscard]] godot::World3D *_mirrored_world() const;
    const MainMesh *_main_mesh_for(const godot::Ref<godot::Mesh> &p_mesh);
    void _drop_unused_meshes();
    static uint32_t _material_index(const godot::Ref<godot::Material> &p_material, FrameState &r_frame,
            std::unordered_map<uint64_t, uint32_t> &r_seen);
    [[nodiscard]] bool _read_mesh(const godot::Ref<godot::Mesh> &p_mesh, MeshUpload &r_upload, bool &r_deforms) const;

    void _apply_on_render_thread();
    void _release_on_render_thread();
    bool _ensure_render_resources();
    void _remove_mesh(uint32_t p_mesh_id);
    void _upload_mesh(MeshUpload &p_upload);
    bool _ensure_pool_space(uint32_t p_corners, uint32_t p_vertices, uint32_t p_surfaces);
    bool _repack(uint32_t p_corner_capacity, uint32_t p_vertex_capacity, uint32_t p_surface_capacity);
    bool _build_blas(RenderMesh &r_mesh);
    void _write_surface_records(const RenderMesh &p_mesh);
    bool _ensure_deformed_copies(const FrameState &p_frame);
    void _drop_deformed_copies();
    void _update_deformed();
    bool _ensure_deform_pipeline();
    godot::RID _deform_set(const godot::RID &p_deformed_buffer);
    bool _queue_deform(DeformedInstance &r_entry, RenderMesh &r_copy);
    [[nodiscard]] const RenderMesh *_traced_mesh(const FrameInstance &p_instance) const;
    bool _write_frame(const FrameState &p_frame);
    bool _write_lights(const FrameState &p_frame);
    uint32_t _texture_slot(const godot::RID &p_texture);
    void _age_texture_slots();
    bool _ensure_buffer(godot::RID &r_buffer, uint32_t &r_capacity, uint32_t p_needed, uint32_t p_element_size);
    bool _build_tlas(const std::vector<FrameInstance> &p_instances);
    void _rebuild_uniforms();
    void _free_uniform_sets();

    static LuminaSceneMirror *singleton;

    // Main thread.
    bool frame_hook_connected = false;
    bool log_lifecycle = false;   // the user argument --prism-mirror-log prints starts and releases; else verbose only
    bool tracking = false;
    uint32_t frame_index = 0;
    uint32_t idle_frames = kIdleFramesBeforeRelease;   // idle until the first request
    uint32_t last_seen_request = 0;
    uint32_t next_mesh_id = 1;
    std::unordered_set<uint64_t> tracked_nodes;                // MeshInstance3D object ids
    std::unordered_set<uint64_t> tracked_multimeshes;          // MultiMeshInstance3D object ids
    std::unordered_set<uint64_t> tracked_lights;               // Light3D object ids
    std::unordered_map<uint64_t, MainMesh> main_meshes;        // by Mesh object id
    std::vector<MeshUpload> gathered_uploads;                  // this frame's, handed over at the end of _gather_frame
    std::vector<uint32_t> gathered_removals;
    std::vector<godot::Ref<godot::Material>> gathered_materials;   // one instance's, per surface; scratch

    std::mutex pending_mutex;
    Pending pending;

    std::atomic<uint32_t> request_serial{ 0 };   // bumped by scene_uniform_set() on the render thread
    bool deform_api = false;   // the RenderingServer has patch 0010's instance_get_deformed_surface_* (set once)
    godot::StringName deform_buffer_method;    // their names, made once while the engine runs
    godot::StringName deform_version_method;

    // Render thread.
    godot::RenderingDevice *rd = nullptr;
    godot::RID sampler;
    godot::RID white_texture;
    Pool positions;      // vertex buffer, float xyz per corner (BLAS input)
    Pool indices;        // storage buffer, uint per corner
    Pool attributes;     // storage buffer, kAttributeWords per vertex
    Pool surfaces;       // storage buffer, SurfaceRecord
    std::unordered_map<uint32_t, RenderMesh> render_meshes;       // shared meshes, and deformed copies from kCopyIdBase
    std::unordered_map<int64_t, DeformedInstance> deformed;       // by RenderingServer instance id
    uint32_t next_copy_id = kCopyIdBase;
    uint32_t deformed_frame = 0;     // the render_frame whose poses _update_deformed last brought in
    godot::RID deform_shader;
    godot::RID deform_pipeline;
    godot::RID deform_none;          // bound in place of Godot's buffer for a surface it doesn't deform
    bool deform_failed = false;      // kept across releases: a pass that failed to build once stays off until restart
    std::unordered_map<int64_t, godot::RID> deform_sets;        // by Godot's buffer id (0: deform_none)
    std::vector<uint64_t> deform_versions;                      // one instance's, per geometry; scratch
    std::vector<DeformDispatch> deform_dispatches;              // the frame's; scratch
    std::vector<std::pair<DeformedInstance *, RenderMesh *>> deform_builds;   // the copies whose BLAS to build; scratch
    godot::RID tlas;
    uint32_t tlas_capacity = 0;
    godot::RID instance_buffer;
    uint32_t instance_capacity = 0;
    godot::RID instance_material_buffer;
    uint32_t instance_material_capacity = 0;
    godot::RID material_buffer;
    uint32_t material_capacity = 0;
    godot::RID light_buffer;      // a 16-byte header (the count), then LightRecords
    uint32_t light_capacity = 0;  // in LightRecords, header included
    // Slots stay put while their texture is in use, so the set of textures, and with it the uniform set, changes
    // only when textures come and go. Slot 0 is white and never reused.
    std::vector<TextureSlot> texture_slots;
    std::unordered_map<int64_t, uint32_t> slot_by_texture;     // RenderingServer texture id -> slot
    std::vector<uint32_t> free_texture_slots;
    uint32_t render_frame = 0;
    // What each pool entry was last given, so _build_tlas sets only what changed.
    struct PoolValues {
        godot::RID blas;
        godot::Transform3D transform;   // identity, as a new entry's is
        uint32_t mask = UINT32_MAX;     // no instance has these
        uint32_t flags = UINT32_MAX;
    };
    std::vector<godot::Ref<godot::RDAccelerationStructureInstance>> tlas_instance_pool;
    std::vector<PoolValues> tlas_pool_values;                                        // per pool entry
    godot::TypedArray<godot::RDAccelerationStructureInstance> tlas_instance_array;  // the pool's first entries, as tlas_build takes them
    std::vector<FrameInstance> built_instances;   // what the TLAS was last built from; empty when it needs a build
    godot::TypedArray<godot::RDUniform> uniforms;
    std::unordered_map<int64_t, godot::RID> uniform_sets;      // by shader RID id
    bool uniforms_dirty = true;
    bool scene_ready = false;
};

} // namespace prism
