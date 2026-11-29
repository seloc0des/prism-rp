#include "prism_meshlet_import_plugin.h"

#include "prism_rp/meshlet/meshlet_builder.h"

#include "core/io/resource_saver.h"
#include "core/string/print_string.h"
#include "core/templates/hash_set.h"
#include "scene/3d/mesh_instance_3d.h"
#include "scene/resources/mesh.h"
#include "servers/rendering/rendering_server_types.h"

#include <cstring>
#include <vector>

namespace {

const char *MESHLETS_OPTION = "track_b/meshlets";

using TrackBHeader = RenderingServerTypes::TrackBDataHeader;

// GpuMeshlet in visibility_common.glsl. The GDExtension's PrismMeshletData packs the same record, and
// tests/engine/run_meshlet_import.sh checks the two agree byte for byte.
struct GpuMeshlet {
	uint32_t vertex_offset, triangle_offset, vertex_count, triangle_count;
	float center[3], radius;
	float cone_apex[3], pad;
	float cone_axis[3], cone_cutoff;
};
static_assert(sizeof(GpuMeshlet) == TrackBHeader::MESHLET_STRIDE);

void write_floats(uint8_t *&r_dst, float p_x, float p_y, float p_z, float p_w) {
	const float v[4] = { p_x, p_y, p_z, p_w };
	memcpy(r_dst, v, sizeof(v));
	r_dst += sizeof(v);
}

// One triangle surface's Track B data, laid out as TrackBDataHeader describes, from its LOD0 indices. Empty if the
// surface has no usable triangles.
Vector<uint8_t> build_track_b_data(const Array &p_arrays) {
	const PackedVector3Array positions = p_arrays[Mesh::ARRAY_VERTEX];
	const PackedInt32Array index_array = p_arrays[Mesh::ARRAY_INDEX];
	const uint32_t vertex_count = positions.size();

	std::vector<float> xyz(size_t(vertex_count) * 3);
	for (uint32_t i = 0; i < vertex_count; i++) {
		xyz[3 * i + 0] = float(positions[i].x);
		xyz[3 * i + 1] = float(positions[i].y);
		xyz[3 * i + 2] = float(positions[i].z);
	}
	// A surface without indices draws every three vertices as a triangle.
	std::vector<uint32_t> indices(index_array.is_empty() ? vertex_count : uint32_t(index_array.size()));
	for (uint32_t i = 0; i < indices.size(); i++) {
		indices[i] = index_array.is_empty() ? i : uint32_t(index_array[i]);
	}

	const prism::meshlet::MeshletData built = prism::meshlet::build(xyz.data(), vertex_count, indices.data(), indices.size());
	if (built.meshlets.empty()) {
		return Vector<uint8_t>();
	}

	TrackBHeader header;
	header.meshlet_count = built.meshlets.size();
	header.meshlet_vertex_count = built.vertices.size();
	header.meshlet_triangle_count = built.triangles.size();

	Vector<uint8_t> data;
	data.resize(sizeof(TrackBHeader) + uint64_t(header.meshlet_count) * TrackBHeader::MESHLET_STRIDE +
			(uint64_t(header.meshlet_vertex_count) + header.meshlet_triangle_count) * sizeof(uint32_t) +
			uint64_t(vertex_count) * (TrackBHeader::POSITION_STRIDE + TrackBHeader::ATTRIBUTE_STRIDE));
	uint8_t *dst = data.ptrw();
	memcpy(dst, &header, sizeof(header));
	dst += sizeof(header);

	for (const prism::meshlet::Meshlet &m : built.meshlets) {
		GpuMeshlet g = {};
		g.vertex_offset = m.vertex_offset;
		g.triangle_offset = m.triangle_offset;
		g.vertex_count = m.vertex_count;
		g.triangle_count = m.triangle_count;
		memcpy(g.center, m.center, sizeof(g.center));
		g.radius = m.radius;
		memcpy(g.cone_apex, m.cone_apex, sizeof(g.cone_apex));
		memcpy(g.cone_axis, m.cone_axis, sizeof(g.cone_axis));
		g.cone_cutoff = m.cone_cutoff;
		memcpy(dst, &g, sizeof(g));
		dst += sizeof(g);
	}
	memcpy(dst, built.vertices.data(), built.vertices.size() * sizeof(uint32_t));
	dst += built.vertices.size() * sizeof(uint32_t);
	memcpy(dst, built.triangles.data(), built.triangles.size() * sizeof(uint32_t));
	dst += built.triangles.size() * sizeof(uint32_t);

	for (uint32_t i = 0; i < vertex_count; i++) {
		write_floats(dst, xyz[3 * i + 0], xyz[3 * i + 1], xyz[3 * i + 2], 1.0f);
	}

	// A missing stream gets the harmless value Track B's shaders expect: an up normal, an X tangent, zero UVs.
	const PackedVector3Array normals = p_arrays[Mesh::ARRAY_NORMAL];
	const PackedFloat32Array tangents = p_arrays[Mesh::ARRAY_TANGENT];
	const PackedVector2Array uvs = p_arrays[Mesh::ARRAY_TEX_UV];
	const PackedVector2Array uv2s = p_arrays[Mesh::ARRAY_TEX_UV2];
	const bool has_normals = uint32_t(normals.size()) == vertex_count;
	const bool has_tangents = uint32_t(tangents.size()) == vertex_count * 4;
	const bool has_uvs = uint32_t(uvs.size()) == vertex_count;
	const bool has_uv2s = uint32_t(uv2s.size()) == vertex_count;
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
		const Vector<uint8_t> data = build_track_b_data(p_mesh->surface_get_arrays(i));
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
