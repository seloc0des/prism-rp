#include "prism_meshlet_import_plugin.h"

#include "prism_rp/meshlet/cluster_lod_builder.h"

#include "core/io/resource_saver.h"
#include "core/string/print_string.h"
#include "core/templates/hash_set.h"
#include "scene/3d/mesh_instance_3d.h"
#include "scene/resources/material.h"
#include "scene/resources/mesh.h"
#include "servers/rendering/rendering_server_types.h"

#include <cstring>
#include <vector>

namespace {

const char *MESHLETS_OPTION = "track_b/meshlets";

using TrackBHeader = RenderingServerTypes::TrackBDataHeader;
static_assert(sizeof(prism::meshlet::GpuMeshlet) == TrackBHeader::MESHLET_STRIDE);
static_assert(sizeof(prism::meshlet::GpuMeshletLod) == TrackBHeader::LOD_STRIDE);

void write_floats(uint8_t *&r_dst, float p_x, float p_y, float p_z, float p_w) {
	const float v[4] = { p_x, p_y, p_z, p_w };
	memcpy(r_dst, v, sizeof(v));
	r_dst += sizeof(v);
}

// Simplifying a surface that isn't fully opaque thins its cards and holes, so it keeps full detail only. The GDExtension's
// PrismMeshletBuilder applies the same rule. A material set on a MeshInstance3D later isn't known here.
bool simplifies(const Ref<Material> &p_material) {
	const Ref<BaseMaterial3D> base = p_material;
	return base.is_null() || base->get_transparency() == BaseMaterial3D::TRANSPARENCY_DISABLED;
}

// One triangle surface's Track B data, laid out as TrackBDataHeader describes: its cluster LOD hierarchy, full detail
// first. Empty if the surface has no usable triangles.
Vector<uint8_t> build_track_b_data(const Array &p_arrays, bool p_simplify) {
	const PackedVector3Array positions = p_arrays[Mesh::ARRAY_VERTEX];
	const PackedInt32Array index_array = p_arrays[Mesh::ARRAY_INDEX];
	const PackedVector3Array normals = p_arrays[Mesh::ARRAY_NORMAL];
	const PackedFloat32Array tangents = p_arrays[Mesh::ARRAY_TANGENT];
	const PackedVector2Array uvs = p_arrays[Mesh::ARRAY_TEX_UV];
	const PackedVector2Array uv2s = p_arrays[Mesh::ARRAY_TEX_UV2];
	const uint32_t vertex_count = positions.size();
	const bool has_normals = uint32_t(normals.size()) == vertex_count;
	const bool has_tangents = uint32_t(tangents.size()) == vertex_count * 4;
	const bool has_uvs = uint32_t(uvs.size()) == vertex_count;
	const bool has_uv2s = uint32_t(uv2s.size()) == vertex_count;

	std::vector<float> xyz(size_t(vertex_count) * 3), normal_floats, uv_floats, uv2_floats;
	for (uint32_t i = 0; i < vertex_count; i++) {
		xyz[3 * i + 0] = float(positions[i].x);
		xyz[3 * i + 1] = float(positions[i].y);
		xyz[3 * i + 2] = float(positions[i].z);
	}
	if (has_normals) {
		normal_floats.resize(size_t(vertex_count) * 3);
		for (uint32_t i = 0; i < vertex_count; i++) {
			normal_floats[3 * i + 0] = float(normals[i].x);
			normal_floats[3 * i + 1] = float(normals[i].y);
			normal_floats[3 * i + 2] = float(normals[i].z);
		}
	}
	if (has_uvs) {
		uv_floats.resize(size_t(vertex_count) * 2);
		for (uint32_t i = 0; i < vertex_count; i++) {
			uv_floats[2 * i + 0] = float(uvs[i].x);
			uv_floats[2 * i + 1] = float(uvs[i].y);
		}
	}
	if (has_uv2s) {
		uv2_floats.resize(size_t(vertex_count) * 2);
		for (uint32_t i = 0; i < vertex_count; i++) {
			uv2_floats[2 * i + 0] = float(uv2s[i].x);
			uv2_floats[2 * i + 1] = float(uv2s[i].y);
		}
	}
	// A surface without indices draws every three vertices as a triangle.
	std::vector<uint32_t> indices(index_array.is_empty() ? vertex_count : uint32_t(index_array.size()));
	for (uint32_t i = 0; i < indices.size(); i++) {
		indices[i] = index_array.is_empty() ? i : uint32_t(index_array[i]);
	}

	prism::meshlet::LodInput input;
	input.positions = xyz.data();
	input.vertex_count = vertex_count;
	input.normals = has_normals ? normal_floats.data() : nullptr;
	input.uvs = has_uvs ? uv_floats.data() : nullptr;
	input.uv2s = has_uv2s ? uv2_floats.data() : nullptr;
	input.indices = indices.data();
	input.index_count = indices.size();
	prism::meshlet::LodSettings settings;
	settings.simplify = p_simplify;
	const prism::meshlet::ClusterLodData built = prism::meshlet::build_cluster_lod(input, settings);
	if (built.meshlets.meshlets.empty()) {
		return Vector<uint8_t>();
	}

	TrackBHeader header;
	header.meshlet_count = built.meshlets.meshlets.size();
	header.meshlet_vertex_count = built.meshlets.vertices.size();
	header.meshlet_triangle_count = built.meshlets.triangles.size();
	header.lod0_meshlet_count = built.lod0_meshlet_count;

	Vector<uint8_t> data;
	data.resize(sizeof(TrackBHeader) + uint64_t(header.meshlet_count) * (TrackBHeader::MESHLET_STRIDE + TrackBHeader::LOD_STRIDE) +
			(uint64_t(header.meshlet_vertex_count) + header.meshlet_triangle_count) * sizeof(uint32_t) +
			uint64_t(vertex_count) * (TrackBHeader::POSITION_STRIDE + TrackBHeader::ATTRIBUTE_STRIDE));
	uint8_t *dst = data.ptrw();
	memcpy(dst, &header, sizeof(header));
	dst += sizeof(header);
	prism::meshlet::pack_gpu_meshlets(built, dst);
	dst += size_t(header.meshlet_count) * TrackBHeader::MESHLET_STRIDE;
	prism::meshlet::pack_gpu_meshlet_lods(built, dst);
	dst += size_t(header.meshlet_count) * TrackBHeader::LOD_STRIDE;
	memcpy(dst, built.meshlets.vertices.data(), built.meshlets.vertices.size() * sizeof(uint32_t));
	dst += built.meshlets.vertices.size() * sizeof(uint32_t);
	memcpy(dst, built.meshlets.triangles.data(), built.meshlets.triangles.size() * sizeof(uint32_t));
	dst += built.meshlets.triangles.size() * sizeof(uint32_t);

	for (uint32_t i = 0; i < vertex_count; i++) {
		write_floats(dst, xyz[3 * i + 0], xyz[3 * i + 1], xyz[3 * i + 2], 1.0f);
	}

	// A missing stream gets the harmless value Track B's shaders expect: an up normal, an X tangent, zero UVs.
	for (uint32_t i = 0; i < vertex_count; i++) {
		const Vector3 n = has_normals ? normals[i] : Vector3(0, 1, 0);
		write_floats(dst, n.x, n.y, n.z, 0.0f);
		if (has_tangents) {
			write_floats(dst, tangents[4 * i + 0], tangents[4 * i + 1], tangents[4 * i + 2], tangents[4 * i + 3]);
		} else {
			write_floats(dst, 1.0f, 0.0f, 0.0f, 1.0f);
		}
		const Vector2 uv = has_uvs ? uvs[i] : Vector2();
		const Vector2 uv2 = has_uv2s ? uv2s[i] : Vector2();
		write_floats(dst, uv.x, uv.y, uv2.x, uv2.y);
	}
	return data;
}

// Returns how many surfaces got meshlets. Track B draws neither blend shapes nor skinned surfaces, so those keep
// only the stock data. The surfaces go back in through the same array a saved mesh loads from.
int bake_mesh(const Ref<ArrayMesh> &p_mesh) {
	if (p_mesh->get_blend_shape_count() > 0) {
		return 0;
	}
	Array surfaces = p_mesh->get("_surfaces");
	int baked = 0;
	for (int i = 0; i < surfaces.size(); i++) {
		if (p_mesh->surface_get_primitive_type(i) != Mesh::PRIMITIVE_TRIANGLES || (p_mesh->surface_get_format(i) & Mesh::ARRAY_FORMAT_BONES)) {
			continue;
		}
		const Vector<uint8_t> data = build_track_b_data(p_mesh->surface_get_arrays(i), simplifies(p_mesh->surface_get_material(i)));
		if (data.is_empty()) {
			continue;
		}
		Dictionary surface = surfaces[i];
		surface["prism_track_b"] = data;
		baked++;
	}
	if (baked > 0) {
		p_mesh->set("_surfaces", surfaces);
	}
	return baked;
}

void bake_node(Node *p_node, HashSet<ArrayMesh *> &r_seen, int &r_surfaces) {
	if (MeshInstance3D *mesh_instance = Object::cast_to<MeshInstance3D>(p_node)) {
		const Ref<ArrayMesh> mesh = mesh_instance->get_mesh();
		if (mesh.is_valid() && !r_seen.has(mesh.ptr())) {
			r_seen.insert(mesh.ptr());
			const int baked = bake_mesh(mesh);
			r_surfaces += baked;
			// A mesh saved to its own file ("Save to File" in the import settings) was written before this runs.
			if (baked > 0 && mesh->get_path().is_resource_file()) {
				if (ResourceSaver::save(mesh, mesh->get_path()) != OK) {
					ERR_PRINT(vformat("[Prism RP] Couldn't save the Track B meshlets to '%s'.", mesh->get_path()));
				}
			}
		}
	}
	for (int i = 0; i < p_node->get_child_count(); i++) {
		bake_node(p_node->get_child(i), r_seen, r_surfaces);
	}
}

} // namespace

void PrismMeshletImportPlugin::get_import_options(const String &p_path, List<ResourceImporter::ImportOption> *r_options) {
	r_options->push_back(ResourceImporter::ImportOption(PropertyInfo(Variant::BOOL, MESHLETS_OPTION), true));
}

void PrismMeshletImportPlugin::post_process(Node *p_scene, const HashMap<StringName, Variant> &p_options) {
	const Variant *enabled = p_options.getptr(MESHLETS_OPTION);
	if (enabled != nullptr && !bool(*enabled)) {
		return;
	}
	HashSet<ArrayMesh *> seen;
	int surfaces = 0;
	bake_node(p_scene, seen, surfaces);
	print_verbose(vformat("[Prism RP] Baked Track B meshlets into %d surface(s).", surfaces));
}
