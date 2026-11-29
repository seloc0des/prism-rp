#include "prism_rp/lumina_scene_mirror.h"
#include "prism_rp/prism_rd_utils.h"
#include "prism_rp/prism_telemetry.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/base_material3d.hpp>
#include <godot_cpp/classes/directional_light3d.hpp>
#include <godot_cpp/classes/editor_interface.hpp>
#include <godot_cpp/classes/engine.hpp>
#include <godot_cpp/classes/geometry_instance3d.hpp>
#include <godot_cpp/classes/light3d.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/mesh_instance3d.hpp>
#include <godot_cpp/classes/multi_mesh.hpp>
#include <godot_cpp/classes/multi_mesh_instance3d.hpp>
#include <godot_cpp/classes/omni_light3d.hpp>
#include <godot_cpp/classes/os.hpp>
#include <godot_cpp/classes/primitive_mesh.hpp>
#include <godot_cpp/classes/project_settings.hpp>
#include <godot_cpp/classes/rd_acceleration_structure_geometry.hpp>
#include <godot_cpp/classes/rd_sampler_state.hpp>
#include <godot_cpp/classes/rd_texture_format.hpp>
#include <godot_cpp/classes/rd_texture_view.hpp>
#include <godot_cpp/classes/rendering_server.hpp>
#include <godot_cpp/classes/scene_tree.hpp>
#include <godot_cpp/classes/spot_light3d.hpp>
#include <godot_cpp/classes/texture2d.hpp>
#include <godot_cpp/classes/viewport.hpp>
#include <godot_cpp/classes/window.hpp>
#include <godot_cpp/classes/world3d.hpp>
#include <godot_cpp/core/object.hpp>
#include <godot_cpp/variant/callable_method_pointer.hpp>
#include <godot_cpp/variant/packed_byte_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

namespace prism {

using godot::RenderingDevice;

LuminaSceneMirror *LuminaSceneMirror::singleton = nullptr;

namespace {

constexpr uint32_t kCornerBytes = 3 * sizeof(float);
constexpr uint32_t kMinPoolElements = 4096;
constexpr uint32_t kMinTableElements = 64;

// Same guard as PrismTelemetry: the RenderingServer is registered after extensions initialize.
godot::RenderingServer *rendering_server_if_ready() {
    godot::Engine *engine = godot::Engine::get_singleton();
    if (engine == nullptr || !engine->has_singleton("RenderingServer")) {
        return nullptr;
    }
    return godot::RenderingServer::get_singleton();
}

godot::SceneTree *scene_tree() {
    return godot::Object::cast_to<godot::SceneTree>(godot::Engine::get_singleton()->get_main_loop());
}

godot::PackedByteArray to_bytes(const void *p_data, size_t p_size) {
    godot::PackedByteArray bytes;
    bytes.resize(static_cast<int64_t>(p_size));
    if (p_size > 0) {
        std::memcpy(bytes.ptrw(), p_data, p_size);
    }
    return bytes;
}

template <typename T>
godot::PackedByteArray vector_bytes(const std::vector<T> &p_values) {
    return to_bytes(p_values.data(), p_values.size() * sizeof(T));
}

uint32_t float_bits(float p_value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &p_value, sizeof(bits));
    return bits;
}

// unpackUnorm4x8 order: r in the low byte.
uint32_t pack_unorm4x8(const godot::Color &p_color) {
    auto channel = [](float p_v) { return static_cast<uint32_t>(std::lround(std::clamp(p_v, 0.0f, 1.0f) * 255.0f)); };
    return channel(p_color.r) | (channel(p_color.g) << 8) | (channel(p_color.b) << 16) | (channel(p_color.a) << 24);
}

// As packHalf2x16: p_x in the low half.
uint32_t pack_half2(float p_x, float p_y) {
    return static_cast<uint32_t>(godot::Math::make_half_float(p_x)) | (static_cast<uint32_t>(godot::Math::make_half_float(p_y)) << 16);
}

// Octahedral encoding (lumina_oct_decode's inverse) as unpackSnorm2x16, x in the low half.
uint32_t pack_oct_normal(const godot::Vector3 &p_normal) {
    const float sum = std::abs(p_normal.x) + std::abs(p_normal.y) + std::abs(p_normal.z);
    if (sum <= 0.0f) {
        return 0;
    }
    float x = p_normal.x / sum;
    float y = p_normal.y / sum;
    if (p_normal.z < 0.0f) {
        const float ox = (1.0f - std::abs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float oy = (1.0f - std::abs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = ox;
        y = oy;
    }
    auto snorm16 = [](float p_v) {
        return static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(std::lround(std::clamp(p_v, -1.0f, 1.0f) * 32767.0f))));
    };
    return snorm16(x) | (snorm16(y) << 16);
}

// Ray-query facing is decided on the raw vertex numbers as DXR does (front = clockwise in a left-handed frame),
// which makes Godot's clockwise front faces (right-handed) back faces. Flipping keeps "front" meaning the side
// Godot draws: its front for CULL_BACK and CULL_DISABLED, its back for CULL_FRONT.
uint32_t instance_flags_for(godot::BaseMaterial3D::CullMode p_cull, bool p_opaque) {
    uint32_t flags = p_opaque ? static_cast<uint32_t>(RenderingDevice::ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT) : 0u;
    switch (p_cull) {
        case godot::BaseMaterial3D::CULL_DISABLED:
            flags |= RenderingDevice::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT |
                RenderingDevice::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FLIP_FACING_BIT;
            break;
        case godot::BaseMaterial3D::CULL_FRONT:
            break;
        default:
            flags |= RenderingDevice::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FLIP_FACING_BIT;
            break;
    }
    return flags;
}

godot::BaseMaterial3D::CullMode cull_mode_of(const godot::Ref<godot::Material> &p_material) {
    const auto *base = godot::Object::cast_to<godot::BaseMaterial3D>(p_material.ptr());
    return base != nullptr ? base->get_cull_mode() : godot::BaseMaterial3D::CULL_BACK;
}

uint32_t mask_for(godot::GeometryInstance3D::ShadowCastingSetting p_setting) {
    switch (p_setting) {
        case godot::GeometryInstance3D::SHADOW_CASTING_SETTING_OFF:
            return LuminaSceneMirror::kMaskCamera;
        case godot::GeometryInstance3D::SHADOW_CASTING_SETTING_SHADOWS_ONLY:
            return LuminaSceneMirror::kMaskShadow;
        default:
            return LuminaSceneMirror::kMaskCamera | LuminaSceneMirror::kMaskShadow;
    }
}

// Whether Godot's GI sees p_instance in p_world: visible, gi_mode not Disabled.
bool gi_sees(godot::GeometryInstance3D *p_instance, godot::World3D *p_world) {
    return p_world != nullptr && p_instance->is_visible_in_tree() &&
            p_instance->get_gi_mode() != godot::GeometryInstance3D::GI_MODE_DISABLED && p_instance->get_world_3d().ptr() == p_world;
}

bool is_triangle_surface(const godot::Ref<godot::Mesh> &p_mesh, int32_t p_surface) {
    if (const auto *array_mesh = godot::Object::cast_to<godot::ArrayMesh>(p_mesh.ptr()); array_mesh != nullptr) {
        return array_mesh->surface_get_primitive_type(p_surface) == godot::Mesh::PRIMITIVE_TRIANGLES;
    }
    return godot::Object::cast_to<godot::PrimitiveMesh>(p_mesh.ptr()) != nullptr;
}

godot::Ref<godot::RDUniform> make_uniform(godot::RenderingDevice::UniformType p_type, int32_t p_binding, const godot::RID &p_id) {
    godot::Ref<godot::RDUniform> uniform;
    uniform.instantiate();
    uniform->set_uniform_type(p_type);
    uniform->set_binding(p_binding);
    uniform->add_id(p_id);
    return uniform;
}

} // namespace

LuminaSceneMirror *LuminaSceneMirror::get_singleton() { return singleton; }
void LuminaSceneMirror::set_singleton(LuminaSceneMirror *p_mirror) { singleton = p_mirror; }

void LuminaSceneMirror::connect_frame_hook() {
    godot::RenderingServer *rs = rendering_server_if_ready();
    if (rs == nullptr || frame_hook_connected) {
        return;
    }
    rs->connect("frame_pre_draw", callable_mp(this, &LuminaSceneMirror::_on_frame_pre_draw));
    frame_hook_connected = true;
    deform_buffer_method = "instance_get_deformed_surface_buffer";
    deform_version_method = "instance_get_deformed_surface_version";
    deform_api = rs->has_method(deform_buffer_method) && rs->has_method(deform_version_method);
    log_lifecycle = godot::OS::get_singleton()->get_cmdline_user_args().has("--prism-mirror-log");
}

void LuminaSceneMirror::_log(const godot::String &p_message) const {
    if (log_lifecycle) {
        godot::UtilityFunctions::print(p_message);
    } else {
        godot::UtilityFunctions::print_verbose(p_message);
    }
}

// Extension shutdown. The GPU side was released when the scene tree's root left the tree.
void LuminaSceneMirror::disconnect_frame_hook() {
    godot::RenderingServer *rs = rendering_server_if_ready();
    if (rs == nullptr || !frame_hook_connected) {
        return;
    }
    const godot::Callable cb = callable_mp(this, &LuminaSceneMirror::_on_frame_pre_draw);
    if (rs->is_connected("frame_pre_draw", cb)) {
        rs->disconnect("frame_pre_draw", cb);
    }
    frame_hook_connected = false;
}

godot::RID LuminaSceneMirror::scene_uniform_set(const godot::RID &p_shader) {
    request_serial.fetch_add(1, std::memory_order_relaxed);
    if (!scene_ready) {
        return godot::RID();
    }
    _update_deformed();
    if (!scene_ready) {
        return godot::RID();
    }
    godot::RID &set = uniform_sets[p_shader.get_id()];
    // RenderingDevice frees a set along with any resource it uses, the shader included.
    if (!set.is_valid() || !rd->uniform_set_is_valid(set)) {
        set = rd->uniform_set_create(uniforms, p_shader, 1);
    }
    return set;
}

// --- Main thread -----------------------------------------------------------------------------------------------

void LuminaSceneMirror::_on_frame_pre_draw() {
    ++frame_index;
    const uint32_t serial = request_serial.load(std::memory_order_relaxed);
    if (serial != last_seen_request) {
        last_seen_request = serial;
        idle_frames = 0;
    } else if (idle_frames < kIdleFramesBeforeRelease) {
        ++idle_frames;
    }

    if (idle_frames >= kIdleFramesBeforeRelease) {
        if (tracking) {
            _stop_tracking();
        }
        return;
    }
    if (!tracking) {
        _start_tracking();
    }
    if (!tracking) {
        return;
    }
    _gather_frame();
    if (godot::RenderingServer *rs = rendering_server_if_ready(); rs != nullptr) {
        rs->call_on_render_thread(callable_mp(this, &LuminaSceneMirror::_apply_on_render_thread));
    }
}

void LuminaSceneMirror::_start_tracking() {
    godot::SceneTree *tree = scene_tree();
    if (tree == nullptr || tree->get_root() == nullptr) {
        return;
    }
    tree->connect("node_added", callable_mp(this, &LuminaSceneMirror::_on_node_added));
    tree->connect("node_removed", callable_mp(this, &LuminaSceneMirror::_on_node_removed));
    // Releases the GPU side while the RenderingServer still runs: the root leaves the tree when the main loop ends.
    tree->get_root()->connect("tree_exiting", callable_mp(this, &LuminaSceneMirror::_stop_tracking));
    tracking = true;
    _log("[Prism RP] Lumina scene mirror: following the scene tree.");
    if (static_cast<bool>(godot::ProjectSettings::get_singleton()->get_setting("rendering/lights_and_shadows/use_physical_light_units"))) {
        WARN_PRINT_ONCE("[Prism RP] Lumina scene mirror: physical light units aren't read yet; lights off screen will be too bright or too dark.");
    }

    std::vector<godot::Node *> stack = { tree->get_root() };
    while (!stack.empty()) {
        godot::Node *node = stack.back();
        stack.pop_back();
        _on_node_added(node);
        for (int32_t i = 0; i < node->get_child_count(true); ++i) {
            stack.push_back(node->get_child(i, true));
        }
    }
}

void LuminaSceneMirror::_stop_tracking() {
    if (!tracking) {
        return;
    }
    tracking = false;
    if (godot::SceneTree *tree = scene_tree(); tree != nullptr) {
        tree->disconnect("node_added", callable_mp(this, &LuminaSceneMirror::_on_node_added));
        tree->disconnect("node_removed", callable_mp(this, &LuminaSceneMirror::_on_node_removed));
        const godot::Callable on_exit = callable_mp(this, &LuminaSceneMirror::_stop_tracking);
        if (tree->get_root() != nullptr && tree->get_root()->is_connected("tree_exiting", on_exit)) {
            tree->get_root()->disconnect("tree_exiting", on_exit);
        }
    }
    const godot::Callable on_changed = callable_mp(this, &LuminaSceneMirror::_on_mesh_changed);
    for (const auto &[mesh_object_id, mesh] : main_meshes) {
        godot::Object *object = godot::ObjectDB::get_instance(mesh_object_id);
        if (object != nullptr && object->is_connected("changed", on_changed)) {
            object->disconnect("changed", on_changed);
        }
    }
    tracked_nodes.clear();
    tracked_multimeshes.clear();
    tracked_lights.clear();
    main_meshes.clear();
    {
        std::lock_guard lock(pending_mutex);
        pending = Pending{};
        pending.release = true;
    }
    if (godot::RenderingServer *rs = rendering_server_if_ready(); rs != nullptr) {
        rs->call_on_render_thread(callable_mp(this, &LuminaSceneMirror::_apply_on_render_thread));
    }
}

void LuminaSceneMirror::_on_node_added(godot::Node *p_node) {
    if (godot::Object::cast_to<godot::MeshInstance3D>(p_node) != nullptr) {
        tracked_nodes.insert(p_node->get_instance_id());
    } else if (godot::Object::cast_to<godot::MultiMeshInstance3D>(p_node) != nullptr) {
        tracked_multimeshes.insert(p_node->get_instance_id());
    } else if (godot::Object::cast_to<godot::Light3D>(p_node) != nullptr) {
        tracked_lights.insert(p_node->get_instance_id());
    }
}

void LuminaSceneMirror::_on_node_removed(godot::Node *p_node) {
    tracked_nodes.erase(p_node->get_instance_id());
    tracked_multimeshes.erase(p_node->get_instance_id());
    tracked_lights.erase(p_node->get_instance_id());
}

void LuminaSceneMirror::_on_mesh_changed(uint64_t p_mesh_object_id) {
    if (auto it = main_meshes.find(p_mesh_object_id); it != main_meshes.end()) {
        it->second.dirty = true;
    }
}

godot::World3D *LuminaSceneMirror::_mirrored_world() const {
    godot::Viewport *viewport = nullptr;
    if (godot::Engine::get_singleton()->is_editor_hint()) {
        godot::EditorInterface *editor = godot::EditorInterface::get_singleton();
        godot::Node *edited = editor != nullptr ? editor->get_edited_scene_root() : nullptr;
        viewport = edited != nullptr ? edited->get_viewport() : nullptr;
    } else if (godot::SceneTree *tree = scene_tree(); tree != nullptr) {
        viewport = tree->get_root();
    }
    return viewport != nullptr ? viewport->find_world_3d().ptr() : nullptr;
}

void LuminaSceneMirror::_gather_frame() {
    godot::World3D *world = _mirrored_world();
    FrameState frame;
    frame.materials.emplace_back();   // index 0: Godot's default material, white and opaque
    std::unordered_map<uint64_t, uint32_t> material_seen;

    for (auto it = tracked_nodes.begin(); it != tracked_nodes.end();) {
        auto *instance = godot::Object::cast_to<godot::MeshInstance3D>(godot::ObjectDB::get_instance(*it));
        if (instance == nullptr) {
            it = tracked_nodes.erase(it);
            continue;
        }
        ++it;
        _gather_instance(instance, world, frame, material_seen);
    }
    for (auto it = tracked_multimeshes.begin(); it != tracked_multimeshes.end();) {
        auto *node = godot::Object::cast_to<godot::MultiMeshInstance3D>(godot::ObjectDB::get_instance(*it));
        if (node == nullptr) {
            it = tracked_multimeshes.erase(it);
            continue;
        }
        ++it;
        _gather_multimesh(node, world, frame, material_seen);
    }
    for (auto it = tracked_lights.begin(); it != tracked_lights.end();) {
        auto *light = godot::Object::cast_to<godot::Light3D>(godot::ObjectDB::get_instance(*it));
        if (light == nullptr) {
            it = tracked_lights.erase(it);
            continue;
        }
        ++it;
        _gather_light(light, world, frame);
    }
    _drop_unused_meshes();
    gathered_materials.clear();   // keeps no material alive between frames

    std::lock_guard lock(pending_mutex);
    for (MeshUpload &upload : gathered_uploads) {
        pending.uploads.push_back(std::move(upload));
    }
    pending.removals.insert(pending.removals.end(), gathered_removals.begin(), gathered_removals.end());
    gathered_uploads.clear();
    gathered_removals.clear();
    pending.frame = std::move(frame);
    pending.has_frame = true;
}

void LuminaSceneMirror::_gather_instance(godot::MeshInstance3D *p_instance, godot::World3D *p_world, FrameState &r_frame,
        std::unordered_map<uint64_t, uint32_t> &r_material_seen) {
    if (!gi_sees(p_instance, p_world)) {
        return;
    }
    const godot::Ref<godot::Mesh> mesh = p_instance->get_mesh();
    if (mesh.is_null()) {
        return;
    }
    const MainMesh *main_mesh = _main_mesh_for(mesh);
    if (main_mesh == nullptr || main_mesh->mesh_id == 0) {
        return;
    }
    gathered_materials.resize(main_mesh->surface_count);
    for (uint32_t s = 0; s < main_mesh->surface_count; ++s) {
        gathered_materials[s] = p_instance->get_active_material(static_cast<int32_t>(s));
    }
    FrameInstance instance = _frame_instance(*main_mesh, gathered_materials, mask_for(p_instance->get_cast_shadows_setting()), r_frame, r_material_seen);
    instance.transform = p_instance->get_global_transform();
    // Godot deforms a blend-shape mesh always, a skinned one only with a skeleton to follow.
    if (main_mesh->deforms) {
        const auto *array_mesh = godot::Object::cast_to<godot::ArrayMesh>(mesh.ptr());
        if (!p_instance->get_skeleton_path().is_empty() || (array_mesh != nullptr && array_mesh->get_blend_shape_count() > 0)) {
            instance.deformed = p_instance->get_instance();
        }
    }
    r_frame.instances.push_back(instance);
}

// Every instance Godot draws (the visible instance count's worth) becomes a TLAS instance; they share the node's
// materials and differ in transform and colour.
void LuminaSceneMirror::_gather_multimesh(godot::MultiMeshInstance3D *p_node, godot::World3D *p_world, FrameState &r_frame,
        std::unordered_map<uint64_t, uint32_t> &r_material_seen) {
    if (!gi_sees(p_node, p_world)) {
        return;
    }
    const godot::Ref<godot::MultiMesh> multimesh = p_node->get_multimesh();
    if (multimesh.is_null() || multimesh->get_transform_format() != godot::MultiMesh::TRANSFORM_3D) {
        return;
    }
    const int32_t total = multimesh->get_instance_count();
    const int32_t visible = multimesh->get_visible_instance_count();
    const int32_t count = visible < 0 ? total : std::min(visible, total);
    const godot::Ref<godot::Mesh> mesh = multimesh->get_mesh();
    if (count <= 0 || mesh.is_null()) {
        return;
    }
    const MainMesh *main_mesh = _main_mesh_for(mesh);
    if (main_mesh == nullptr || main_mesh->mesh_id == 0) {
        return;
    }
    // Reading one instance makes Godot keep the buffer on the CPU (a copy of it, twice its size with motion vectors),
    // as setting instances one by one does. A MultiMesh loaded from a scene has no CPU copy, and get_buffer() would
    // read it back from the GPU every frame.
    static_cast<void>(multimesh->get_instance_transform(0));
    const godot::PackedFloat32Array buffer = multimesh->get_buffer();
    const bool colors = multimesh->is_using_colors();
    const int64_t stride = 12 + (colors ? 4 : 0) + (multimesh->is_using_custom_data() ? 4 : 0);
    if (buffer.size() < stride * count) {
        return;
    }
    const godot::Ref<godot::Material> material_override = p_node->get_material_override();
    gathered_materials.resize(main_mesh->surface_count);
    for (uint32_t s = 0; s < main_mesh->surface_count; ++s) {
        gathered_materials[s] = material_override.is_valid() ? material_override : mesh->surface_get_material(static_cast<int32_t>(s));
    }
    const FrameInstance shared = _frame_instance(*main_mesh, gathered_materials, mask_for(p_node->get_cast_shadows_setting()), r_frame, r_material_seen);
    const godot::Transform3D node_transform = p_node->get_global_transform();
    r_frame.instances.reserve(r_frame.instances.size() + static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        // Godot's layout: each row of the basis followed by that component of the origin, then the colour.
        const float *d = buffer.ptr() + i * stride;
        FrameInstance instance = shared;
        instance.transform = node_transform * godot::Transform3D(d[0], d[1], d[2], d[4], d[5], d[6], d[8], d[9], d[10], d[3], d[7], d[11]);
        if (colors) {
            instance.color_rg = pack_half2(d[12], d[13]);
            instance.color_ba = pack_half2(d[14], d[15]);
        }
        r_frame.instances.push_back(instance);
    }
}

// An instance of p_mesh with p_materials (one per surface) appended to the frame's instance materials; the caller
// sets its transform.
LuminaSceneMirror::FrameInstance LuminaSceneMirror::_frame_instance(const MainMesh &p_mesh,
        const std::vector<godot::Ref<godot::Material>> &p_materials, uint32_t p_mask, FrameState &r_frame,
        std::unordered_map<uint64_t, uint32_t> &r_material_seen) {
    FrameInstance instance;
    instance.mesh_id = p_mesh.mesh_id;
    instance.mask = p_mask;
    instance.material_base = static_cast<uint32_t>(r_frame.instance_materials.size());
    bool opaque = true;
    for (const godot::Ref<godot::Material> &material : p_materials) {
        const uint32_t index = _material_index(material, r_frame, r_material_seen);
        opaque = opaque && (r_frame.materials[index].record.flags & (kMaterialAlphaTest | kMaterialSkip)) == 0;
        r_frame.instance_materials.push_back(index);
    }
    // Ray flags cull per instance, so the first surface's cull mode stands for the whole mesh.
    instance.flags = instance_flags_for(cull_mode_of(p_materials.front()), opaque);   // a mirrored mesh has a surface
    return instance;
}

// The lights Godot's GI uses: not bake mode Disabled, and for a directional light not Sky Only. Colour, energy and
// falloff as the forward renderer applies them, times indirect energy as Godot's SDFGI and VoxelGI take it.
void LuminaSceneMirror::_gather_light(godot::Light3D *p_light, godot::World3D *p_world, FrameState &r_frame) {
    if (p_world == nullptr || !p_light->is_visible_in_tree() || p_light->get_world_3d().ptr() != p_world ||
            p_light->get_bake_mode() == godot::Light3D::BAKE_DISABLED ||
            (p_light->is_editor_only() && !godot::Engine::get_singleton()->is_editor_hint())) {
        return;
    }
    LightRecord record;
    if (const auto *directional = godot::Object::cast_to<godot::DirectionalLight3D>(p_light); directional != nullptr) {
        if (directional->get_sky_mode() == godot::DirectionalLight3D::SKY_MODE_SKY_ONLY) {
            return;
        }
        record.info[0] = kLightDirectional;
    } else if (godot::Object::cast_to<godot::OmniLight3D>(p_light) != nullptr) {
        record.info[0] = kLightOmni;
    } else if (godot::Object::cast_to<godot::SpotLight3D>(p_light) != nullptr) {
        record.info[0] = kLightSpot;
        // Godot takes the cosine as is. Below about 0.014 degrees it rounds to 1 in a float, and the cone falloff
        // divides by 1 - cos: a NaN the cache's running average would keep.
        const float angle = std::max(static_cast<float>(p_light->get_param(godot::Light3D::PARAM_SPOT_ANGLE)), 0.05f);
        record.spot[0] = std::cos(angle * std::numbers::pi_v<float> / 180.0f);
        // Godot's 1 / attenuation, sign kept (a negative one leaves the cone dark), without dividing by zero.
        const float attenuation = static_cast<float>(p_light->get_param(godot::Light3D::PARAM_SPOT_ATTENUATION));
        record.spot[1] = 1.0f / (std::abs(attenuation) < 1e-4f ? std::copysign(1e-4f, attenuation) : attenuation);
    } else {
        return;   // AreaLight3D: not mirrored yet
    }
    const float energy = static_cast<float>(p_light->get_param(godot::Light3D::PARAM_ENERGY) * p_light->get_param(godot::Light3D::PARAM_INDIRECT_ENERGY)) *
        (p_light->is_negative() ? -1.0f : 1.0f);
    if (energy == 0.0f) {
        return;
    }
    if (r_frame.lights.size() >= kMaxLights) {
        WARN_PRINT_ONCE("[Prism RP] Lumina scene mirror: more GI lights than it holds; the rest light nothing off screen.");
        return;
    }
    const godot::Transform3D xf = p_light->get_global_transform();
    const godot::Vector3 forward = -xf.basis.get_column(2).normalized();
    const godot::Color color = p_light->get_color().srgb_to_linear();
    record.color[0] = color.r * energy;
    record.color[1] = color.g * energy;
    record.color[2] = color.b * energy;
    record.position[0] = static_cast<float>(xf.origin.x);
    record.position[1] = static_cast<float>(xf.origin.y);
    record.position[2] = static_cast<float>(xf.origin.z);
    record.position[3] = 1.0f / std::max(static_cast<float>(p_light->get_param(godot::Light3D::PARAM_RANGE)), 0.001f);   // as Godot
    record.direction[0] = static_cast<float>(forward.x);
    record.direction[1] = static_cast<float>(forward.y);
    record.direction[2] = static_cast<float>(forward.z);
    record.direction[3] = static_cast<float>(p_light->get_param(godot::Light3D::PARAM_ATTENUATION));
    record.info[1] = p_light->has_shadow() ? 1u : 0u;
    r_frame.lights.push_back(record);
}

const LuminaSceneMirror::MainMesh *LuminaSceneMirror::_main_mesh_for(const godot::Ref<godot::Mesh> &p_mesh) {
    const uint64_t key = p_mesh->get_instance_id();
    auto [it, inserted] = main_meshes.try_emplace(key);
    MainMesh &mesh = it->second;
    mesh.last_used_frame = frame_index;
    if (inserted) {
        p_mesh->connect("changed", callable_mp(this, &LuminaSceneMirror::_on_mesh_changed).bind(key));
    }
    if (mesh.dirty) {
        if (mesh.mesh_id != 0) {
            gathered_removals.push_back(mesh.mesh_id);
        }
        mesh = MainMesh{};
        mesh.last_used_frame = frame_index;
    }
    if (mesh.mesh_id == 0 && mesh.mirrorable) {
        MeshUpload upload;
        mesh.surface_count = static_cast<uint32_t>(p_mesh->get_surface_count());
        mesh.mirrorable = _read_mesh(p_mesh, upload, mesh.deforms);
        if (mesh.mirrorable) {
            upload.mesh_id = next_mesh_id++;
            mesh.mesh_id = upload.mesh_id;
            gathered_uploads.push_back(std::move(upload));
        }
    }
    return &mesh;
}

// Meshes nobody has drawn for a while leave the GPU; entries go once their Mesh is freed.
void LuminaSceneMirror::_drop_unused_meshes() {
    for (auto it = main_meshes.begin(); it != main_meshes.end();) {
        MainMesh &mesh = it->second;
        const bool freed = godot::ObjectDB::get_instance(it->first) == nullptr;
        if (mesh.mesh_id != 0 && (freed || frame_index - mesh.last_used_frame > kUnusedFramesBeforeDrop)) {
            gathered_removals.push_back(mesh.mesh_id);
            mesh.mesh_id = 0;
        }
        it = freed ? main_meshes.erase(it) : std::next(it);
    }
}

uint32_t LuminaSceneMirror::_material_index(const godot::Ref<godot::Material> &p_material, FrameState &r_frame,
        std::unordered_map<uint64_t, uint32_t> &r_seen) {
    const auto *base = godot::Object::cast_to<godot::BaseMaterial3D>(p_material.ptr());
    if (base == nullptr) {
        return 0;   // no material, or a ShaderMaterial: drawn here as Godot's default material
    }
    const uint64_t key = base->get_instance_id();
    if (auto it = r_seen.find(key); it != r_seen.end()) {
        return it->second;
    }

    FrameMaterial material;
    MaterialRecord &record = material.record;
    const godot::Color albedo = base->get_albedo();
    const godot::Color linear = albedo.srgb_to_linear();
    record.albedo[0] = linear.r;
    record.albedo[1] = linear.g;
    record.albedo[2] = linear.b;
    record.albedo[3] = albedo.a;
    const godot::Vector3 scale = base->get_uv1_scale();
    const godot::Vector3 offset = base->get_uv1_offset();
    record.uv_transform[0] = scale.x;
    record.uv_transform[1] = scale.y;
    record.uv_transform[2] = offset.x;
    record.uv_transform[3] = offset.y;
    if (const godot::Ref<godot::Texture2D> texture = base->get_texture(godot::BaseMaterial3D::TEXTURE_ALBEDO); texture.is_valid()) {
        material.albedo_texture = texture->get_rid();
    }
    // As BaseMaterial3D's shader: (colour + texture) x energy, or (colour x texture) x energy. Emission on UV2 is read
    // on UV1, the only set mirrored.
    if (base->get_feature(godot::BaseMaterial3D::FEATURE_EMISSION)) {
        const godot::Color emission = base->get_emission().srgb_to_linear();
        record.emission[0] = emission.r;
        record.emission[1] = emission.g;
        record.emission[2] = emission.b;
        record.emission[3] = base->get_emission_energy_multiplier();
        if (const godot::Ref<godot::Texture2D> texture = base->get_texture(godot::BaseMaterial3D::TEXTURE_EMISSION); texture.is_valid()) {
            material.emission_texture = texture->get_rid();
        }
        if (base->get_emission_operator() == godot::BaseMaterial3D::EMISSION_OP_MULTIPLY) {
            record.flags |= kMaterialEmissionMultiply;
        }
    }
    if (base->get_cull_mode() == godot::BaseMaterial3D::CULL_DISABLED) {
        record.flags |= kMaterialDoubleSided;
    }
    switch (base->get_transparency()) {
        case godot::BaseMaterial3D::TRANSPARENCY_ALPHA_SCISSOR:
            record.flags |= kMaterialAlphaTest;
            record.alpha_scissor = base->get_alpha_scissor_threshold();
            break;
        case godot::BaseMaterial3D::TRANSPARENCY_ALPHA_HASH:
            record.flags |= kMaterialAlphaTest;   // Godot's hash is a per-pixel dither; a ray takes its mean, a 0.5 cut
            break;
        case godot::BaseMaterial3D::TRANSPARENCY_ALPHA:
        case godot::BaseMaterial3D::TRANSPARENCY_ALPHA_DEPTH_PRE_PASS:
            record.flags |= kMaterialSkip;
            break;
        default:
            break;
    }
    if (base->get_flag(godot::BaseMaterial3D::FLAG_ALBEDO_FROM_VERTEX_COLOR)) {
        record.flags |= kMaterialVertexColor;
        if (base->get_flag(godot::BaseMaterial3D::FLAG_SRGB_VERTEX_COLOR)) {
            record.flags |= kMaterialVertexColorSrgb;
        }
    }

    const uint32_t index = static_cast<uint32_t>(r_frame.materials.size());
    r_frame.materials.push_back(material);
    r_seen.emplace(key, index);
    return index;
}

// Reads every triangle surface, a skinned or blend-shape ArrayMesh in its rest pose. Returns false when there is
// nothing to mirror: no triangles, or a mesh Godot deforms while the RenderingServer can't say how (no patch 0010).
// r_deforms says whether its instances follow Godot's deformation, which the deform pass reads in Godot's uncompressed
// 3D vertex layout.
// An ArrayMesh's arrays come back from the GPU, stalling it, so its format is checked before anything is read.
bool LuminaSceneMirror::_read_mesh(const godot::Ref<godot::Mesh> &p_mesh, MeshUpload &r_upload, bool &r_deforms) const {
    r_deforms = false;
    const auto *array_mesh = godot::Object::cast_to<godot::ArrayMesh>(p_mesh.ptr());
    if (array_mesh != nullptr) {
        bool deforming = array_mesh->get_blend_shape_count() > 0;
        bool readable = true;
        for (int32_t s = 0; s < array_mesh->get_surface_count(); ++s) {
            const int64_t format = array_mesh->surface_get_format(s);
            deforming = deforming || (format & godot::Mesh::ARRAY_FORMAT_BONES) != 0;
            readable = readable && (format & (godot::Mesh::ARRAY_FLAG_COMPRESS_ATTRIBUTES | godot::Mesh::ARRAY_FLAG_USE_2D_VERTICES)) == 0;
        }
        if (deforming && !deform_api) {
            return false;
        }
        r_deforms = deforming && readable;
    }
    for (int32_t s = 0; s < p_mesh->get_surface_count(); ++s) {
        if (!is_triangle_surface(p_mesh, s)) {
            continue;
        }
        const godot::Array arrays = p_mesh->surface_get_arrays(s);
        if (arrays.size() != godot::Mesh::ARRAY_MAX) {
            continue;
        }
        if (array_mesh == nullptr && arrays[godot::Mesh::ARRAY_BONES].get_type() != godot::Variant::NIL) {
            return false;   // a PrimitiveMesh with bones, such as the trail meshes
        }
        const godot::PackedVector3Array vertices = arrays[godot::Mesh::ARRAY_VERTEX];
        const godot::PackedVector3Array normals = arrays[godot::Mesh::ARRAY_NORMAL];
        const godot::PackedVector2Array uvs = arrays[godot::Mesh::ARRAY_TEX_UV];
        const godot::PackedColorArray colors = arrays[godot::Mesh::ARRAY_COLOR];
        godot::PackedInt32Array index_array = arrays[godot::Mesh::ARRAY_INDEX];
        const int64_t vertex_count = vertices.size();
        if (index_array.is_empty()) {
            index_array.resize(vertex_count);
            for (int64_t i = 0; i < vertex_count; ++i) {
                index_array.set(i, static_cast<int32_t>(i));
            }
        }
        const int64_t corner_count = index_array.size() - index_array.size() % 3;
        if (corner_count == 0) {
            continue;
        }

        SurfaceGeometry geometry;
        geometry.material_slot = static_cast<uint32_t>(s);
        if (r_deforms) {
            const int64_t format = array_mesh->surface_get_format(s);
            geometry.deform.has_normal = (format & godot::Mesh::ARRAY_FORMAT_NORMAL) != 0;
            geometry.deform.normal_stride = (geometry.deform.has_normal ? 1u : 0u) + ((format & godot::Mesh::ARRAY_FORMAT_TANGENT) != 0 ? 1u : 0u);
        }
        geometry.corners.reserve(static_cast<size_t>(corner_count) * 3);
        geometry.indices.reserve(static_cast<size_t>(corner_count));
        bool valid = true;
        for (int64_t c = 0; c < corner_count && valid; ++c) {
            const int32_t index = index_array[c];
            valid = index >= 0 && index < vertex_count;
            if (valid) {
                const godot::Vector3 &p = vertices[index];
                geometry.corners.insert(geometry.corners.end(), { p.x, p.y, p.z });
                geometry.indices.push_back(static_cast<uint32_t>(index));
            }
        }
        if (!valid) {
            continue;
        }
        geometry.attributes.reserve(static_cast<size_t>(vertex_count) * kAttributeWords);
        for (int64_t v = 0; v < vertex_count; ++v) {
            const godot::Vector2 uv = v < uvs.size() ? uvs[v] : godot::Vector2();
            geometry.attributes.push_back(float_bits(uv.x));
            geometry.attributes.push_back(float_bits(uv.y));
            geometry.attributes.push_back(v < colors.size() ? pack_unorm4x8(colors[v]) : 0xFFFFFFFFu);
            geometry.attributes.push_back(v < normals.size() ? pack_oct_normal(normals[v]) : 0u);
        }
        r_upload.surfaces.push_back(std::move(geometry));
    }
    return !r_upload.surfaces.empty();
}

// --- Render thread ---------------------------------------------------------------------------------------------

void LuminaSceneMirror::_apply_on_render_thread() {
    Pending work;
    {
        std::lock_guard lock(pending_mutex);
        std::swap(work, pending);
    }
    if (work.release) {
        _release_on_render_thread();
    }
    if ((work.uploads.empty() && !work.has_frame) || !_ensure_render_resources()) {
        return;
    }

    ScopedPassTimer timer("lumina_scene_mirror", godot::Color(0.40f, 0.75f, 0.45f, 1.0f));
    for (const uint32_t mesh_id : work.removals) {
        _remove_mesh(mesh_id);
    }
    uint32_t corners = 0;
    uint32_t vertices = 0;
    uint32_t geometries = 0;
    for (const MeshUpload &upload : work.uploads) {
        for (const SurfaceGeometry &surface : upload.surfaces) {
            corners += static_cast<uint32_t>(surface.indices.size());
            vertices += static_cast<uint32_t>(surface.attributes.size() / kAttributeWords);
        }
        geometries += static_cast<uint32_t>(upload.surfaces.size());
    }
    if (!_ensure_pool_space(corners, vertices, geometries)) {
        scene_ready = false;
        return;
    }
    for (MeshUpload &upload : work.uploads) {
        _upload_mesh(upload);
    }
    if (work.has_frame) {
        ++render_frame;
        if (!_ensure_deformed_copies(work.frame)) {
            scene_ready = false;
            return;
        }
        // A TLAS build costs CPU time for every instance, most of it inside RenderingDevice::tlas_build (about 3.5 ms
        // for 10,000 on the Tier 2 machine), so a frame whose instances and meshes are as last built keeps its TLAS.
        const bool tlas_current = work.removals.empty() && work.uploads.empty() && tlas.is_valid() &&
                !work.frame.instances.empty() && work.frame.instances == built_instances;
        scene_ready = _write_frame(work.frame);
        if (scene_ready && !tlas_current) {
            built_instances.clear();   // until a build succeeds
            scene_ready = _build_tlas(work.frame.instances);
            if (scene_ready) {
                built_instances = std::move(work.frame.instances);
            }
        }
    }
    if (scene_ready && uniforms_dirty) {
        _rebuild_uniforms();
    }
}

bool LuminaSceneMirror::_ensure_render_resources() {
    if (rd != nullptr) {
        return true;
    }
    godot::RenderingDevice *device = godot::RenderingServer::get_singleton()->get_rendering_device();
    if (device == nullptr || !device->has_feature(RenderingDevice::SUPPORTS_RAY_QUERY)) {
        return false;
    }

    godot::Ref<godot::RDSamplerState> state;
    state.instantiate();
    state->set_mag_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
    state->set_min_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
    state->set_mip_filter(RenderingDevice::SAMPLER_FILTER_LINEAR);
    state->set_repeat_u(RenderingDevice::SAMPLER_REPEAT_MODE_REPEAT);
    state->set_repeat_v(RenderingDevice::SAMPLER_REPEAT_MODE_REPEAT);
    godot::RID new_sampler = device->sampler_create(state);

    godot::Ref<godot::RDTextureFormat> format;
    format.instantiate();
    format->set_format(RenderingDevice::DATA_FORMAT_R8G8B8A8_UNORM);
    format->set_width(1);
    format->set_height(1);
    format->set_usage_bits(RenderingDevice::TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice::TEXTURE_USAGE_CAN_UPDATE_BIT);
    godot::PackedByteArray white;
    white.resize(4);
    white.fill(255);
    godot::TypedArray<godot::PackedByteArray> data;
    data.push_back(white);
    godot::RID new_white = device->texture_create(format, memnew(godot::RDTextureView), data);
    if (!new_sampler.is_valid() || !new_white.is_valid()) {
        rd_utils::free_rid(device, new_sampler);
        rd_utils::free_rid(device, new_white);
        return false;
    }
    rd = device;
    sampler = new_sampler;
    white_texture = new_white;
    texture_slots = { TextureSlot{ 0, white_texture, 0 } };
    uniforms_dirty = true;
    return true;
}

void LuminaSceneMirror::_release_on_render_thread() {
    if (rd == nullptr) {
        return;
    }
    _log(godot::String("[Prism RP] Lumina scene mirror: released (") + godot::itos(static_cast<int64_t>(render_meshes.size())) + " meshes).");
    _free_uniform_sets();
    rd_utils::free_rid(rd, tlas);
    for (auto &[mesh_id, mesh] : render_meshes) {
        rd_utils::free_rid(rd, mesh.blas);
    }
    render_meshes.clear();
    deformed.clear();
    deform_sets.clear();   // freed with the pools and the shader
    rd_utils::free_compute_stage(rd, deform_pipeline, deform_shader);
    rd_utils::free_rid(rd, deform_none);
    for (Pool *pool : { &positions, &indices, &attributes, &surfaces }) {
        rd_utils::free_rid(rd, pool->buffer);
        *pool = Pool{};
    }
    rd_utils::free_rid(rd, instance_buffer);
    rd_utils::free_rid(rd, instance_material_buffer);
    rd_utils::free_rid(rd, material_buffer);
    rd_utils::free_rid(rd, light_buffer);
    rd_utils::free_rid(rd, sampler);
    rd_utils::free_rid(rd, white_texture);
    tlas_capacity = instance_capacity = instance_material_capacity = material_capacity = light_capacity = 0;
    texture_slots.clear();
    slot_by_texture.clear();
    free_texture_slots.clear();
    tlas_instance_pool.clear();
    tlas_pool_values.clear();
    tlas_instance_array.clear();
    built_instances.clear();
    uniforms.clear();
    uniforms_dirty = true;
    scene_ready = false;
    rd = nullptr;
}

void LuminaSceneMirror::_remove_mesh(uint32_t p_mesh_id) {
    auto it = render_meshes.find(p_mesh_id);
    if (it == render_meshes.end()) {
        return;
    }
    rd_utils::free_rid(rd, it->second.blas);   // its pool ranges stay as holes until the next repack
    render_meshes.erase(it);
}

// A mesh whose BLAS fails stays out of the scene until it changes: the main thread keeps its id.
void LuminaSceneMirror::_upload_mesh(MeshUpload &p_upload) {
    RenderMesh mesh;
    mesh.corner_base = positions.used;
    mesh.vertex_base = attributes.used;
    mesh.surface_base = surfaces.used;
    std::vector<float> corner_data;
    std::vector<uint32_t> index_data;
    std::vector<uint32_t> attribute_data;
    for (const SurfaceGeometry &surface : p_upload.surfaces) {
        GeometryRange range;
        range.corner_offset = mesh.corner_count;
        range.vertex_offset = mesh.vertex_count;
        range.triangle_count = static_cast<uint32_t>(surface.indices.size() / 3);
        range.vertex_count = static_cast<uint32_t>(surface.attributes.size() / kAttributeWords);
        range.material_slot = surface.material_slot;
        range.deform = surface.deform;
        mesh.geometries.push_back(range);
        mesh.corner_count += static_cast<uint32_t>(surface.indices.size());
        mesh.vertex_count += static_cast<uint32_t>(surface.attributes.size() / kAttributeWords);
        corner_data.insert(corner_data.end(), surface.corners.begin(), surface.corners.end());
        index_data.insert(index_data.end(), surface.indices.begin(), surface.indices.end());
        attribute_data.insert(attribute_data.end(), surface.attributes.begin(), surface.attributes.end());
    }
    rd->buffer_update(positions.buffer, mesh.corner_base * kCornerBytes, mesh.corner_count * kCornerBytes, vector_bytes(corner_data));
    rd->buffer_update(indices.buffer, mesh.corner_base * sizeof(uint32_t), mesh.corner_count * sizeof(uint32_t), vector_bytes(index_data));
    rd->buffer_update(attributes.buffer, mesh.vertex_base * kAttributeWords * sizeof(uint32_t),
        mesh.vertex_count * kAttributeWords * sizeof(uint32_t), vector_bytes(attribute_data));
    positions.used += mesh.corner_count;
    indices.used += mesh.corner_count;
    attributes.used += mesh.vertex_count;
    surfaces.used += static_cast<uint32_t>(mesh.geometries.size());

    _write_surface_records(mesh);
    if (!_build_blas(mesh)) {
        godot::UtilityFunctions::push_error("[Prism RP] Lumina scene mirror: a mesh's BLAS failed to build; it is left out.");
        return;
    }
    render_meshes.emplace(p_upload.mesh_id, std::move(mesh));
}

bool LuminaSceneMirror::_ensure_pool_space(uint32_t p_corners, uint32_t p_vertices, uint32_t p_surfaces) {
    if (positions.buffer.is_valid() && positions.used + p_corners <= positions.capacity &&
            attributes.used + p_vertices <= attributes.capacity && surfaces.used + p_surfaces <= surfaces.capacity) {
        return true;
    }
    uint32_t live_corners = p_corners;
    uint32_t live_vertices = p_vertices;
    uint32_t live_surfaces = p_surfaces;
    for (const auto &[mesh_id, mesh] : render_meshes) {
        live_corners += mesh.corner_count;
        live_vertices += mesh.vertex_count;
        live_surfaces += static_cast<uint32_t>(mesh.geometries.size());
    }
    auto grown = [](uint32_t p_live) { return std::max(p_live + p_live / 2, kMinPoolElements); };
    return _repack(grown(live_corners), grown(live_vertices), grown(live_surfaces));
}

// Moves every live mesh into new pools of the given capacities, dropping holes, and rebuilds the BLASes against them.
bool LuminaSceneMirror::_repack(uint32_t p_corner_capacity, uint32_t p_vertex_capacity, uint32_t p_surface_capacity) {
    const uint32_t as_input = RenderingDevice::BUFFER_CREATION_DEVICE_ADDRESS_BIT |
        RenderingDevice::BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT | RenderingDevice::BUFFER_CREATION_AS_STORAGE_BIT;
    Pool new_positions{ rd->vertex_buffer_create(p_corner_capacity * kCornerBytes, godot::PackedByteArray(), as_input), p_corner_capacity, 0 };
    Pool new_indices{ rd->storage_buffer_create(p_corner_capacity * sizeof(uint32_t)), p_corner_capacity, 0 };
    Pool new_attributes{ rd->storage_buffer_create(p_vertex_capacity * kAttributeWords * sizeof(uint32_t)), p_vertex_capacity, 0 };
    Pool new_surfaces{ rd->storage_buffer_create(p_surface_capacity * sizeof(SurfaceRecord)), p_surface_capacity, 0 };
    if (!new_positions.buffer.is_valid() || !new_indices.buffer.is_valid() || !new_attributes.buffer.is_valid() || !new_surfaces.buffer.is_valid()) {
        for (Pool *pool : { &new_positions, &new_indices, &new_attributes, &new_surfaces }) {
            rd_utils::free_rid(rd, pool->buffer);
        }
        godot::UtilityFunctions::push_error("[Prism RP] Lumina scene mirror: could not allocate its geometry buffers.");
        return false;
    }

    for (auto &[mesh_id, mesh] : render_meshes) {
        if (mesh.corner_count > 0) {
            rd->buffer_copy(positions.buffer, new_positions.buffer, mesh.corner_base * kCornerBytes, new_positions.used * kCornerBytes, mesh.corner_count * kCornerBytes);
            rd->buffer_copy(indices.buffer, new_indices.buffer, mesh.corner_base * sizeof(uint32_t), new_indices.used * sizeof(uint32_t), mesh.corner_count * sizeof(uint32_t));
        }
        if (mesh.vertex_count > 0) {
            const uint32_t stride = kAttributeWords * sizeof(uint32_t);
            rd->buffer_copy(attributes.buffer, new_attributes.buffer, mesh.vertex_base * stride, new_attributes.used * stride, mesh.vertex_count * stride);
        }
        rd_utils::free_rid(rd, mesh.blas);   // it reads the old position pool
        mesh.corner_base = new_positions.used;
        mesh.vertex_base = new_attributes.used;
        mesh.surface_base = new_surfaces.used;
        new_positions.used += mesh.corner_count;
        new_indices.used += mesh.corner_count;
        new_attributes.used += mesh.vertex_count;
        new_surfaces.used += static_cast<uint32_t>(mesh.geometries.size());
    }
    for (Pool *pool : { &positions, &indices, &attributes, &surfaces }) {
        rd_utils::free_rid(rd, pool->buffer);
    }
    positions = new_positions;
    indices = new_indices;
    attributes = new_attributes;
    surfaces = new_surfaces;
    uniforms_dirty = true;
    deform_sets.clear();       // freed with the old pools
    built_instances.clear();   // the TLAS reads BLASes rebuilt here

    for (auto it = render_meshes.begin(); it != render_meshes.end();) {
        _write_surface_records(it->second);
        if ((it->second.deformed_copy && !it->second.posed) || _build_blas(it->second)) {
            ++it;
        } else {
            godot::UtilityFunctions::push_error("[Prism RP] Lumina scene mirror: a mesh's BLAS failed to rebuild; it is left out.");
            it = render_meshes.erase(it);
        }
    }
    return true;
}

bool LuminaSceneMirror::_build_blas(RenderMesh &r_mesh) {
    // Non-indexed: Godot 4.7.2's blas_create checks an index buffer's largest index, which release builds never
    // record (it stays 0xFFFFFFFF), so an indexed BLAS fails in every release export.
    godot::TypedArray<godot::RDAccelerationStructureGeometry> geometries;
    for (const GeometryRange &range : r_mesh.geometries) {
        godot::Ref<godot::RDAccelerationStructureGeometry> geometry;
        geometry.instantiate();
        geometry->set_flags(0);   // not opaque: instances whose materials all are say so with FORCE_OPAQUE
        geometry->set_vertex_buffer(positions.buffer);
        geometry->set_vertex_offset((r_mesh.corner_base + range.corner_offset) * kCornerBytes);
        geometry->set_vertex_stride(kCornerBytes);
        geometry->set_vertex_count(range.triangle_count * 3);
        geometry->set_vertex_format(RenderingDevice::DATA_FORMAT_R32G32B32_SFLOAT);
        geometries.push_back(geometry);
    }
    r_mesh.blas = rd->blas_create(geometries, r_mesh.deformed_copy ? RenderingDevice::ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT
                                                                   : RenderingDevice::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
    if (!r_mesh.blas.is_valid()) {
        return false;
    }
    if (rd->blas_build(r_mesh.blas) != godot::OK) {
        rd_utils::free_rid(rd, r_mesh.blas);
        return false;
    }
    return true;
}

void LuminaSceneMirror::_write_surface_records(const RenderMesh &p_mesh) {
    std::vector<SurfaceRecord> records;
    records.reserve(p_mesh.geometries.size());
    for (const GeometryRange &range : p_mesh.geometries) {
        records.push_back({ p_mesh.corner_base + range.corner_offset, p_mesh.vertex_base + range.vertex_offset, range.triangle_count, range.material_slot });
    }
    rd->buffer_update(surfaces.buffer, p_mesh.surface_base * sizeof(SurfaceRecord),
        static_cast<uint32_t>(records.size() * sizeof(SurfaceRecord)), vector_bytes(records));
}

// Gives every deformed instance this frame draws a copy of its mesh in the pools, still without a pose, and drops the
// copies of instances gone for a while. Done here, before any pass asks for the scene, because making room can repack,
// and a repack frees the buffers the passes' uniform sets hold.
bool LuminaSceneMirror::_ensure_deformed_copies(const FrameState &p_frame) {
    std::vector<DeformedInstance *> new_copies;
    uint32_t corners = 0;
    uint32_t vertices = 0;
    uint32_t geometries = 0;
    for (const FrameInstance &instance : p_frame.instances) {
        if (!instance.deformed.is_valid()) {
            continue;
        }
        DeformedInstance &entry = deformed[instance.deformed.get_id()];
        entry.instance = instance.deformed;
        entry.last_used_frame = render_frame;
        if (entry.source_mesh_id == instance.mesh_id && render_meshes.contains(entry.copy_id)) {
            continue;
        }
        _remove_mesh(entry.copy_id);   // its mesh changed, or its copy's BLAS failed in a repack
        entry.copy_id = 0;
        entry.source_mesh_id = instance.mesh_id;
        const auto source = render_meshes.find(instance.mesh_id);
        if (source == render_meshes.end()) {
            continue;   // its upload failed
        }
        corners += source->second.corner_count;
        vertices += source->second.vertex_count;
        geometries += static_cast<uint32_t>(source->second.geometries.size());
        new_copies.push_back(&entry);   // unordered_map keeps its elements in place
    }
    _drop_deformed_copies();
    if (new_copies.empty()) {
        return true;
    }
    if (!_ensure_pool_space(corners, vertices, geometries)) {
        return false;
    }
    for (DeformedInstance *entry : new_copies) {
        // Looked up after the repack, which moves the mesh, and drops it if its BLAS fails to rebuild.
        const auto found = render_meshes.find(entry->source_mesh_id);
        if (found == render_meshes.end()) {
            continue;   // its copy_id stays 0, so the next frame tries again
        }
        const RenderMesh &source = found->second;
        RenderMesh copy;
        copy.deformed_copy = true;
        copy.corner_base = positions.used;
        copy.corner_count = source.corner_count;
        copy.vertex_base = attributes.used;
        copy.vertex_count = source.vertex_count;
        copy.surface_base = surfaces.used;
        copy.geometries = source.geometries;
        positions.used += copy.corner_count;
        indices.used += copy.corner_count;
        attributes.used += copy.vertex_count;
        surfaces.used += static_cast<uint32_t>(copy.geometries.size());
        _write_surface_records(copy);
        entry->versions.assign(copy.geometries.size(), 0);
        entry->copy_id = next_copy_id++;
        render_meshes.emplace(entry->copy_id, std::move(copy));
    }
    return true;
}

// Copies of instances not drawn for a while leave, their pool ranges holes until the next repack. Uniform sets of
// Godot buffers that are gone were freed along with them.
void LuminaSceneMirror::_drop_deformed_copies() {
    for (auto it = deformed.begin(); it != deformed.end();) {
        if (render_frame - it->second.last_used_frame > kUnusedFramesBeforeDrop) {
            _remove_mesh(it->second.copy_id);
            it = deformed.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = deform_sets.begin(); it != deform_sets.end();) {
        it = rd->uniform_set_is_valid(it->second) ? std::next(it) : deform_sets.erase(it);
    }
}

// Render thread, at the first request of a frame: by then Godot has skinned what this frame draws. Copies every pose
// that changed, rebuilds those BLASes, then the TLAS. Frees nothing, so the uniform sets handed out stay valid.
void LuminaSceneMirror::_update_deformed() {
    if (deformed_frame == render_frame || deformed.empty()) {
        return;
    }
    deformed_frame = render_frame;
    if (!_ensure_deform_pipeline()) {
        return;
    }
    ScopedPassTimer timer("lumina_scene_deform", godot::Color(0.45f, 0.70f, 0.35f, 1.0f));
    deform_dispatches.clear();
    deform_builds.clear();
    bool retrace = false;
    for (auto &[instance_id, entry] : deformed) {
        if (entry.last_used_frame != render_frame) {
            continue;   // not in this frame's scene; its instance may be gone
        }
        if (const auto copy = render_meshes.find(entry.copy_id); copy != render_meshes.end()) {
            retrace = _queue_deform(entry, copy->second) || retrace;
        }
    }
    if (!deform_dispatches.empty()) {
        // No two dispatches write the same range or read one another writes, so they share a list without barriers
        // between them, as Godot's own skinning pass does.
        const int64_t list = rd->compute_list_begin();
        rd->compute_list_bind_compute_pipeline(list, deform_pipeline);
        for (const DeformDispatch &dispatch : deform_dispatches) {
            const godot::PackedByteArray push = rd_utils::make_push_constant_bytes(dispatch.push);
            rd->compute_list_bind_uniform_set(list, dispatch.set, 0);
            rd->compute_list_set_push_constant(list, push, static_cast<uint32_t>(push.size()));
            rd->compute_list_dispatch(list, dispatch.groups, 1, 1);
        }
        rd->compute_list_end();
    }
    for (auto [entry, copy] : deform_builds) {
        retrace = true;
        if (copy->blas.is_valid() ? rd->blas_build(copy->blas) == godot::OK : _build_blas(*copy)) {
            copy->posed = true;
            continue;
        }
        rd_utils::free_rid(rd, copy->blas);
        copy->posed = false;
        std::fill(entry->versions.begin(), entry->versions.end(), 0);
        godot::UtilityFunctions::push_error("[Prism RP] Lumina scene mirror: a deformed instance's BLAS failed to build; it traces its rest pose.");
    }
    if (retrace) {
        // The instances apply built the TLAS from, so their count fits the TLAS and the instance buffer the uniform sets
        // hold: a copy only takes the place of its shared mesh, so no instance that was left out comes in.
        scene_ready = !built_instances.empty() && _build_tlas(built_instances);
        if (!scene_ready) {
            built_instances.clear();   // the next frame builds it again
        }
    }
}

bool LuminaSceneMirror::_ensure_deform_pipeline() {
    if (deform_pipeline.is_valid()) {
        return true;
    }
    if (deform_failed) {
        return false;
    }
    deform_failed = !rd_utils::build_compute_stage(rd, "res://addons/prism_rp/shaders/lumina/lumina_scene_deform.comp.glsl",
            "lumina_scene_deform", deform_shader, deform_pipeline);
    if (!deform_failed) {
        deform_none = rd->storage_buffer_create(16);
        deform_failed = !deform_none.is_valid();
    }
    if (deform_failed) {
        rd_utils::free_compute_stage(rd, deform_pipeline, deform_shader);
        rd_utils::free_rid(rd, deform_none);
        WARN_PRINT_ONCE("[Prism RP] Lumina scene mirror: the deform pass failed to build; skinned and blend-shape meshes stay in their rest pose.");
    }
    return !deform_failed;
}

// The deform pass's set for one of Godot's deformed buffers (or none), with the pools.
godot::RID LuminaSceneMirror::_deform_set(const godot::RID &p_deformed_buffer) {
    godot::RID &set = deform_sets[p_deformed_buffer.is_valid() ? p_deformed_buffer.get_id() : 0];
    if (!set.is_valid() || !rd->uniform_set_is_valid(set)) {
        godot::TypedArray<godot::RDUniform> set_uniforms;
        set_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 0, p_deformed_buffer.is_valid() ? p_deformed_buffer : deform_none));
        set_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 1, positions.buffer));
        set_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 2, indices.buffer));
        set_uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 3, attributes.buffer));
        set = rd->uniform_set_create(set_uniforms, deform_shader, 0);
    }
    return set;
}

// Queues the copies that bring one instance up to Godot's pose. Its first pose fills the whole copy from the shared
// mesh, surfaces Godot doesn't deform included; after that only the surfaces whose version moved are copied again, in
// place. Returns whether the instance goes back to tracing its shared mesh, which the TLAS must be built again for.
bool LuminaSceneMirror::_queue_deform(DeformedInstance &r_entry, RenderMesh &r_copy) {
    godot::RenderingServer *rs = godot::RenderingServer::get_singleton();
    deform_versions.resize(r_copy.geometries.size());
    bool deformed_any = false;
    for (size_t g = 0; g < r_copy.geometries.size(); ++g) {
        deform_versions[g] = static_cast<uint64_t>(static_cast<int64_t>(
                rs->call(deform_version_method, r_entry.instance, static_cast<int64_t>(r_copy.geometries[g].material_slot))));
        deformed_any = deformed_any || deform_versions[g] != 0;
    }
    if (!deformed_any) {
        // Godot doesn't deform it: not yet, or no more (its skeleton went, or Godot made its mesh instance again and
        // hasn't skinned it yet). It traces the shared rest pose until Godot does.
        if (!r_copy.posed) {
            return false;
        }
        r_copy.posed = false;
        std::fill(r_entry.versions.begin(), r_entry.versions.end(), 0);
        return true;
    }
    const RenderMesh *source = &r_copy;
    if (!r_copy.posed) {
        const auto shared = render_meshes.find(r_entry.source_mesh_id);
        if (shared == render_meshes.end()) {
            return false;
        }
        source = &shared->second;
    }
    bool queued = false;
    for (size_t g = 0; g < r_copy.geometries.size(); ++g) {
        const GeometryRange &range = r_copy.geometries[g];
        if (r_copy.posed && deform_versions[g] == r_entry.versions[g]) {
            continue;
        }
        const godot::RID buffer = deform_versions[g] != 0
            ? static_cast<godot::RID>(rs->call(deform_buffer_method, r_entry.instance, static_cast<int64_t>(range.material_slot)))
            : godot::RID();
        if (r_copy.posed && !buffer.is_valid()) {
            continue;   // this surface is no longer deformed while others are: it keeps its last pose
        }
        DeformDispatch dispatch;
        dispatch.set = _deform_set(buffer);
        DeformPushConstants &push = dispatch.push;
        push.src_corner_base = source->corner_base + range.corner_offset;
        push.dst_corner_base = r_copy.corner_base + range.corner_offset;
        push.corner_count = range.triangle_count * 3;
        push.src_vertex_base = source->vertex_base + range.vertex_offset;
        push.dst_vertex_base = r_copy.vertex_base + range.vertex_offset;
        push.vertex_count = range.vertex_count;
        push.normal_offset = range.vertex_count * 3;
        push.normal_stride = range.deform.normal_stride;
        push.flags = buffer.is_valid() ? kDeformFromGodot | (range.deform.has_normal ? kDeformHasNormal : 0u) : 0u;
        dispatch.groups = (std::max(push.corner_count, push.vertex_count) + 63) / 64;
        deform_dispatches.push_back(dispatch);
        r_entry.versions[g] = deform_versions[g];
        queued = true;
    }
    if (queued) {
        deform_builds.emplace_back(&r_entry, &r_copy);
    }
    return false;
}

// The mesh an instance traces: its deformed copy once that holds a pose, else the shared mesh.
const LuminaSceneMirror::RenderMesh *LuminaSceneMirror::_traced_mesh(const FrameInstance &p_instance) const {
    if (p_instance.deformed.is_valid()) {
        if (const auto entry = deformed.find(p_instance.deformed.get_id());
                entry != deformed.end() && entry->second.source_mesh_id == p_instance.mesh_id) {
            if (const auto copy = render_meshes.find(entry->second.copy_id); copy != render_meshes.end() && copy->second.posed) {
                return &copy->second;
            }
        }
    }
    const auto mesh = render_meshes.find(p_instance.mesh_id);
    return mesh != render_meshes.end() ? &mesh->second : nullptr;
}

bool LuminaSceneMirror::_write_frame(const FrameState &p_frame) {
    std::vector<MaterialRecord> records;
    records.reserve(p_frame.materials.size());
    for (const FrameMaterial &material : p_frame.materials) {
        MaterialRecord record = material.record;
        record.albedo_texture = _texture_slot(material.albedo_texture);
        record.emission_texture = _texture_slot(material.emission_texture);
        records.push_back(record);
    }
    _age_texture_slots();

    std::vector<uint32_t> instance_materials = p_frame.instance_materials;
    if (instance_materials.empty()) {
        instance_materials.push_back(0);
    }
    if (!_ensure_buffer(material_buffer, material_capacity, static_cast<uint32_t>(records.size()), sizeof(MaterialRecord)) ||
            !_ensure_buffer(instance_material_buffer, instance_material_capacity, static_cast<uint32_t>(instance_materials.size()), sizeof(uint32_t))) {
        return false;
    }
    rd->buffer_update(material_buffer, 0, static_cast<uint32_t>(records.size() * sizeof(MaterialRecord)), vector_bytes(records));
    rd->buffer_update(instance_material_buffer, 0, static_cast<uint32_t>(instance_materials.size() * sizeof(uint32_t)), vector_bytes(instance_materials));
    return _write_lights(p_frame);
}

bool LuminaSceneMirror::_write_lights(const FrameState &p_frame) {
    constexpr uint32_t kHeaderBytes = 16;
    const uint32_t count = static_cast<uint32_t>(p_frame.lights.size());
    // The header takes less than a record, so one record more covers it.
    if (!_ensure_buffer(light_buffer, light_capacity, count + 1, sizeof(LightRecord))) {
        return false;
    }
    const uint32_t header[4] = { count, 0, 0, 0 };
    godot::PackedByteArray bytes = to_bytes(header, kHeaderBytes);
    bytes.append_array(vector_bytes(p_frame.lights));
    rd->buffer_update(light_buffer, 0, static_cast<uint32_t>(bytes.size()), bytes);
    return true;
}

uint32_t LuminaSceneMirror::_texture_slot(const godot::RID &p_texture) {
    if (!p_texture.is_valid()) {
        return 0;
    }
    const int64_t key = p_texture.get_id();
    const auto found = slot_by_texture.find(key);
    if (found != slot_by_texture.end() && texture_slots[found->second].last_used_frame == render_frame) {
        return found->second;   // already resolved this frame
    }
    // The sRGB view decodes albedo the way Godot's source_color sampling does. Formats without one get the plain view.
    const godot::RID rd_texture = godot::RenderingServer::get_singleton()->texture_get_rd_texture(p_texture, true);
    if (!rd_texture.is_valid() || !rd->texture_is_valid(rd_texture)) {
        return 0;
    }
    uint32_t slot = 0;
    if (found != slot_by_texture.end()) {
        slot = found->second;
    } else if (!free_texture_slots.empty()) {
        slot = free_texture_slots.back();
        free_texture_slots.pop_back();
    } else if (texture_slots.size() < kMaxTextures) {
        slot = static_cast<uint32_t>(texture_slots.size());
        texture_slots.emplace_back();
    } else {
        WARN_PRINT_ONCE("[Prism RP] Lumina scene mirror: more textures than the texture array holds; the rest read as white albedo and no emission.");
        return 0;
    }
    slot_by_texture[key] = slot;
    TextureSlot &entry = texture_slots[slot];
    entry.rs_texture = key;
    entry.last_used_frame = render_frame;
    if (entry.rd_texture != rd_texture) {
        entry.rd_texture = rd_texture;   // new, or Godot replaced the texture's GPU copy
        uniforms_dirty = true;
    }
    return slot;
}

// Frees the slots of textures nobody has used for a while, and at once those whose GPU texture is gone: a uniform
// set can't be made with a freed texture.
void LuminaSceneMirror::_age_texture_slots() {
    for (uint32_t slot = 1; slot < texture_slots.size(); ++slot) {
        TextureSlot &entry = texture_slots[slot];
        if (entry.rs_texture == 0) {
            continue;
        }
        if (render_frame - entry.last_used_frame > kUnusedFramesBeforeDrop || !rd->texture_is_valid(entry.rd_texture)) {
            slot_by_texture.erase(entry.rs_texture);
            entry = TextureSlot{};
            free_texture_slots.push_back(slot);
            uniforms_dirty = true;
        }
    }
}

bool LuminaSceneMirror::_ensure_buffer(godot::RID &r_buffer, uint32_t &r_capacity, uint32_t p_needed, uint32_t p_element_size) {
    if (r_buffer.is_valid() && p_needed <= r_capacity) {
        return true;
    }
    rd_utils::free_rid(rd, r_buffer);
    r_capacity = std::max(p_needed + p_needed / 2, kMinTableElements);
    r_buffer = rd->storage_buffer_create(r_capacity * p_element_size);
    uniforms_dirty = true;
    return r_buffer.is_valid();
}

bool LuminaSceneMirror::_build_tlas(const std::vector<FrameInstance> &p_instances) {
    std::vector<InstanceRecord> records;
    records.reserve(p_instances.size());
    for (const FrameInstance &instance : p_instances) {
        const RenderMesh *mesh = _traced_mesh(instance);
        if (mesh == nullptr) {
            continue;   // its upload failed
        }
        const size_t n = records.size();
        if (n == tlas_instance_pool.size()) {
            tlas_instance_pool.emplace_back();
            tlas_instance_pool.back().instantiate();
            tlas_instance_pool.back()->set_id(static_cast<uint32_t>(n));   // the instance's custom index: its InstanceRecord
            tlas_pool_values.emplace_back();
        }
        // Each setter is a call into the engine, so an entry only gets the values that changed since it was last used.
        const godot::Ref<godot::RDAccelerationStructureInstance> &entry = tlas_instance_pool[n];
        PoolValues &held = tlas_pool_values[n];
        if (held.blas != mesh->blas) {
            entry->set_blas(held.blas = mesh->blas);
        }
        if (held.transform != instance.transform) {
            entry->set_transform(held.transform = instance.transform);
        }
        if (held.mask != instance.mask) {
            entry->set_mask(held.mask = instance.mask);
        }
        if (held.flags != instance.flags) {
            entry->set_flags(held.flags = instance.flags);
        }
        InstanceRecord record;
        record.surface_base = mesh->surface_base;
        record.material_base = instance.material_base;
        record.color_rg = instance.color_rg;
        record.color_ba = instance.color_ba;
        records.push_back(record);
    }
    if (records.empty()) {
        return false;   // nothing to trace: passes leave their input as it is
    }

    const uint32_t count = static_cast<uint32_t>(records.size());
    if (!tlas.is_valid() || count > tlas_capacity) {
        rd_utils::free_rid(rd, tlas);
        tlas_capacity = std::max(count + count / 2, kMinTableElements);
        tlas = rd->tlas_create(tlas_capacity, RenderingDevice::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
        uniforms_dirty = true;
        if (!tlas.is_valid()) {
            return false;
        }
    }
    if (!_ensure_buffer(instance_buffer, instance_capacity, count, sizeof(InstanceRecord))) {
        return false;
    }
    rd->buffer_update(instance_buffer, 0, count * sizeof(InstanceRecord), vector_bytes(records));

    // Entry i of the array is always pool entry i, so the array is only filled where it grows.
    const int64_t filled = tlas_instance_array.size();
    if (filled != count) {
        tlas_instance_array.resize(count);
        for (int64_t i = filled; i < count; ++i) {
            tlas_instance_array[i] = tlas_instance_pool[i];
        }
    }
    return rd->tlas_build(tlas, tlas_instance_array) == godot::OK;
}

void LuminaSceneMirror::_rebuild_uniforms() {
    using U = RenderingDevice::UniformType;
    uniforms.clear();
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 1, positions.buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 2, indices.buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 3, attributes.buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 4, surfaces.buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 5, instance_buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 6, instance_material_buffer));
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 7, material_buffer));
    uniforms.push_back(make_uniform(U::UNIFORM_TYPE_SAMPLER, 8, sampler));
    godot::Ref<godot::RDUniform> textures = make_uniform(U::UNIFORM_TYPE_TEXTURE, 9, white_texture);
    for (uint32_t slot = 1; slot < kMaxTextures; ++slot) {
        const bool used = slot < texture_slots.size() && texture_slots[slot].rs_texture != 0;
        textures->add_id(used ? texture_slots[slot].rd_texture : white_texture);
    }
    uniforms.push_back(textures);
    uniforms.push_back(make_uniform(RenderingDevice::UNIFORM_TYPE_STORAGE_BUFFER, 10, light_buffer));
    _free_uniform_sets();
    uniforms_dirty = false;
}

void LuminaSceneMirror::_free_uniform_sets() {
    for (auto &[shader_id, set] : uniform_sets) {
        if (set.is_valid() && rd->uniform_set_is_valid(set)) {
            rd->free_rid(set);
        }
    }
    uniform_sets.clear();
}

} // namespace prism
