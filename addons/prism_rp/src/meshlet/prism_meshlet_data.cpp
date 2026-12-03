#include "prism_rp/meshlet/prism_meshlet_data.h"
#include "prism_rp/meshlet/cluster_lod_builder.h"

#include <cstring>
#include <vector>

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/base_material3d.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/packed_vector2_array.hpp>
#include <godot_cpp/variant/packed_vector3_array.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

namespace prism {

using meshlet::GpuMeshlet;
static_assert(sizeof(GpuMeshlet) == PrismMeshletData::kMeshletStride);

void PrismMeshletData::_bind_methods() {
    using godot::ClassDB;
    using godot::D_METHOD;
    using godot::PropertyInfo;
    using godot::Variant;
    ClassDB::bind_method(D_METHOD("set_meshlets", "data"), &PrismMeshletData::set_meshlets);
    ClassDB::bind_method(D_METHOD("get_meshlets"), &PrismMeshletData::get_meshlets);
    ClassDB::bind_method(D_METHOD("set_lods", "data"), &PrismMeshletData::set_lods);
    ClassDB::bind_method(D_METHOD("get_lods"), &PrismMeshletData::get_lods);
    ClassDB::bind_method(D_METHOD("set_lod0_meshlet_count", "count"), &PrismMeshletData::set_lod0_meshlet_count);
    ClassDB::bind_method(D_METHOD("get_lod0_meshlet_count"), &PrismMeshletData::get_lod0_meshlet_count);
    ClassDB::bind_method(D_METHOD("set_vertices", "data"), &PrismMeshletData::set_vertices);
    ClassDB::bind_method(D_METHOD("get_vertices"), &PrismMeshletData::get_vertices);
    ClassDB::bind_method(D_METHOD("set_triangles", "data"), &PrismMeshletData::set_triangles);
    ClassDB::bind_method(D_METHOD("get_triangles"), &PrismMeshletData::get_triangles);
    ClassDB::bind_method(D_METHOD("set_source_vertex_count", "count"), &PrismMeshletData::set_source_vertex_count);
    ClassDB::bind_method(D_METHOD("get_source_vertex_count"), &PrismMeshletData::get_source_vertex_count);
    ClassDB::bind_method(D_METHOD("get_meshlet_count"), &PrismMeshletData::get_meshlet_count);
    ClassDB::bind_method(D_METHOD("get_triangle_count"), &PrismMeshletData::get_triangle_count);
    ClassDB::bind_method(D_METHOD("get_meshlet", "index"), &PrismMeshletData::get_meshlet);
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_BYTE_ARRAY, "meshlets"), "set_meshlets", "get_meshlets");
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_BYTE_ARRAY, "lods"), "set_lods", "get_lods");
    ADD_PROPERTY(PropertyInfo(Variant::INT, "lod0_meshlet_count"), "set_lod0_meshlet_count", "get_lod0_meshlet_count");
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "vertices"), "set_vertices", "get_vertices");
    ADD_PROPERTY(PropertyInfo(Variant::PACKED_INT32_ARRAY, "triangles"), "set_triangles", "get_triangles");
    ADD_PROPERTY(PropertyInfo(Variant::INT, "source_vertex_count"), "set_source_vertex_count", "get_source_vertex_count");
}

void PrismMeshletData::set_meshlets(const godot::PackedByteArray &p_data) { meshlets = p_data; }
godot::PackedByteArray PrismMeshletData::get_meshlets() const { return meshlets; }
void PrismMeshletData::set_lods(const godot::PackedByteArray &p_data) { lods = p_data; }
godot::PackedByteArray PrismMeshletData::get_lods() const { return lods; }
void PrismMeshletData::set_lod0_meshlet_count(int32_t p_count) { lod0_meshlet_count = p_count; }
int32_t PrismMeshletData::get_lod0_meshlet_count() const { return lod0_meshlet_count; }
void PrismMeshletData::set_vertices(const godot::PackedInt32Array &p_data) { vertices = p_data; }
godot::PackedInt32Array PrismMeshletData::get_vertices() const { return vertices; }
void PrismMeshletData::set_triangles(const godot::PackedInt32Array &p_data) { triangles = p_data; }
godot::PackedInt32Array PrismMeshletData::get_triangles() const { return triangles; }
void PrismMeshletData::set_source_vertex_count(int32_t p_count) { source_vertex_count = p_count; }
int32_t PrismMeshletData::get_source_vertex_count() const { return source_vertex_count; }

int32_t PrismMeshletData::get_meshlet_count() const {
    return static_cast<int32_t>(meshlets.size() / kMeshletStride);
}

int32_t PrismMeshletData::get_triangle_count() const {
    return static_cast<int32_t>(triangles.size());
}

godot::Dictionary PrismMeshletData::get_meshlet(int32_t p_index) const {
    godot::Dictionary d;
    if (p_index < 0 || p_index >= get_meshlet_count()) {
        return d;
    }
    GpuMeshlet m;
    std::memcpy(&m, meshlets.ptr() + static_cast<int64_t>(p_index) * kMeshletStride, sizeof(m));
    d["vertex_offset"] = static_cast<int64_t>(m.vertex_offset);
    d["triangle_offset"] = static_cast<int64_t>(m.triangle_offset);
    d["vertex_count"] = static_cast<int64_t>(m.vertex_count);
    d["triangle_count"] = static_cast<int64_t>(m.triangle_count);
    d["center"] = godot::Vector3(m.center[0], m.center[1], m.center[2]);
    d["radius"] = m.radius;
    d["cone_apex"] = godot::Vector3(m.cone_apex[0], m.cone_apex[1], m.cone_apex[2]);
    d["cone_axis"] = godot::Vector3(m.cone_axis[0], m.cone_axis[1], m.cone_axis[2]);
    d["cone_cutoff"] = m.cone_cutoff;
    return d;
}

void PrismMeshletBuilder::_bind_methods() {
    godot::ClassDB::bind_static_method("PrismMeshletBuilder",
        godot::D_METHOD("build_surface", "mesh", "surface", "max_vertices", "max_triangles"),
        &PrismMeshletBuilder::build_surface, DEFVAL(64), DEFVAL(124));
}

godot::Ref<PrismMeshletData> PrismMeshletBuilder::build_surface(const godot::Ref<godot::Mesh> &p_mesh, int32_t p_surface,
        int32_t p_max_vertices, int32_t p_max_triangles) {
    godot::Ref<PrismMeshletData> result;
    if (p_mesh.is_null() || p_surface < 0 || p_surface >= p_mesh->get_surface_count()) {
        godot::UtilityFunctions::push_error("[Prism RP] build_surface: invalid mesh or surface index.");
        return result;
    }
    if (p_max_vertices < 3 || p_max_vertices > 256 || p_max_triangles < 4 || p_max_triangles > 256) {
        godot::UtilityFunctions::push_error("[Prism RP] build_surface: max_vertices must be 3-256 and max_triangles 4-256.");
        return result;
    }
    if (const godot::ArrayMesh *array_mesh = godot::Object::cast_to<godot::ArrayMesh>(p_mesh.ptr()); array_mesh != nullptr) {
        if (array_mesh->surface_get_primitive_type(p_surface) != godot::Mesh::PRIMITIVE_TRIANGLES) {
            godot::UtilityFunctions::push_error("[Prism RP] build_surface: only triangle surfaces can be split into meshlets.");
            return result;
        }
    }

    const godot::Array arrays = p_mesh->surface_get_arrays(p_surface);
    const godot::PackedVector3Array positions = arrays[godot::Mesh::ARRAY_VERTEX];
    const godot::PackedInt32Array index_array = arrays[godot::Mesh::ARRAY_INDEX];
    const godot::PackedVector3Array normals = arrays[godot::Mesh::ARRAY_NORMAL];
    const godot::PackedVector2Array uvs = arrays[godot::Mesh::ARRAY_TEX_UV];
    const godot::PackedVector2Array uv2s = arrays[godot::Mesh::ARRAY_TEX_UV2];
    const int64_t vertex_count = positions.size();

    std::vector<float> pos(static_cast<size_t>(vertex_count) * 3), nrm, uv, uv2;
    for (int64_t i = 0; i < vertex_count; ++i) {
        const godot::Vector3 v = positions[i];
        pos[3 * i + 0] = static_cast<float>(v.x);
        pos[3 * i + 1] = static_cast<float>(v.y);
        pos[3 * i + 2] = static_cast<float>(v.z);
    }
    if (normals.size() == vertex_count) {
        nrm.resize(static_cast<size_t>(vertex_count) * 3);
        for (int64_t i = 0; i < vertex_count; ++i) {
            nrm[3 * i + 0] = static_cast<float>(normals[i].x);
            nrm[3 * i + 1] = static_cast<float>(normals[i].y);
            nrm[3 * i + 2] = static_cast<float>(normals[i].z);
        }
    }
    if (uvs.size() == vertex_count) {
        uv.resize(static_cast<size_t>(vertex_count) * 2);
        for (int64_t i = 0; i < vertex_count; ++i) {
            uv[2 * i + 0] = static_cast<float>(uvs[i].x);
            uv[2 * i + 1] = static_cast<float>(uvs[i].y);
        }
    }
    if (uv2s.size() == vertex_count) {
        uv2.resize(static_cast<size_t>(vertex_count) * 2);
        for (int64_t i = 0; i < vertex_count; ++i) {
            uv2[2 * i + 0] = static_cast<float>(uv2s[i].x);
            uv2[2 * i + 1] = static_cast<float>(uv2s[i].y);
        }
    }
    std::vector<uint32_t> idx;
    if (index_array.is_empty()) {   // non-indexed surface: every 3 vertices form a triangle
        idx.resize(static_cast<size_t>(vertex_count));
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint32_t>(i);
    } else {
        idx.resize(static_cast<size_t>(index_array.size()));
        for (int64_t i = 0; i < index_array.size(); ++i) idx[static_cast<size_t>(i)] = static_cast<uint32_t>(index_array[i]);
    }

    meshlet::LodInput input;
    input.positions = pos.data();
    input.vertex_count = static_cast<size_t>(vertex_count);
    input.normals = nrm.empty() ? nullptr : nrm.data();
    input.uvs = uv.empty() ? nullptr : uv.data();
    input.uv2s = uv2.empty() ? nullptr : uv2.data();
    input.indices = idx.data();
    input.index_count = idx.size();
    meshlet::LodSettings settings;
    settings.max_vertices = static_cast<uint32_t>(p_max_vertices);
    settings.max_triangles = static_cast<uint32_t>(p_max_triangles);
    // As the import plugin: simplifying a surface that isn't fully opaque thins its cards and holes.
    const godot::Ref<godot::BaseMaterial3D> material = p_mesh->surface_get_material(p_surface);
    settings.simplify = material.is_null() || material->get_transparency() == godot::BaseMaterial3D::TRANSPARENCY_DISABLED;
    const meshlet::ClusterLodData built = meshlet::build_cluster_lod(input, settings);
    if (built.meshlets.meshlets.empty()) {
        godot::UtilityFunctions::push_error("[Prism RP] build_surface: surface has no valid triangles.");
        return result;
    }

    const int64_t count = static_cast<int64_t>(built.meshlets.meshlets.size());
    godot::PackedByteArray meshlet_bytes, lod_bytes;
    meshlet_bytes.resize(count * PrismMeshletData::kMeshletStride);
    lod_bytes.resize(count * static_cast<int64_t>(sizeof(meshlet::GpuMeshletLod)));
    meshlet::pack_gpu_meshlets(built, meshlet_bytes.ptrw());
    meshlet::pack_gpu_meshlet_lods(built, lod_bytes.ptrw());
    godot::PackedInt32Array verts, tris;
    verts.resize(static_cast<int64_t>(built.meshlets.vertices.size()));
    for (size_t i = 0; i < built.meshlets.vertices.size(); ++i) verts.set(static_cast<int64_t>(i), static_cast<int32_t>(built.meshlets.vertices[i]));
    tris.resize(static_cast<int64_t>(built.meshlets.triangles.size()));
    for (size_t i = 0; i < built.meshlets.triangles.size(); ++i) tris.set(static_cast<int64_t>(i), static_cast<int32_t>(built.meshlets.triangles[i]));

    result.instantiate();
    result->set_meshlets(meshlet_bytes);
    result->set_lods(lod_bytes);
    result->set_lod0_meshlet_count(static_cast<int32_t>(built.lod0_meshlet_count));
    result->set_vertices(verts);
    result->set_triangles(tris);
    result->set_source_vertex_count(static_cast<int32_t>(vertex_count));
    return result;
}

} // namespace prism
