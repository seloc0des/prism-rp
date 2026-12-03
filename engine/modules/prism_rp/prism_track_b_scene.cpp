#include "prism_track_b_scene.h"

#include "core/io/json.h"
#include "core/variant/array.h"
#include "core/variant/dictionary.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"

namespace {

String hex(const void *p_data, uint32_t p_size) {
	return String::hex_encode_buffer(static_cast<const uint8_t *>(p_data), int(p_size));
}

// RID ids use all 64 bits, more than a JSON number holds exactly.
String id(RID p_rid) {
	return String::num_uint64(p_rid.get_id());
}

} // namespace

void PrismTrackBScene::clear() {
	instances.clear();
	sources.clear();
	materials.clear();
}

bool PrismTrackBScene::add_surface(RID p_mesh, uint32_t p_surface_index, void *p_mesh_surface, RID p_material, const Transform3D &p_transform, const Transform3D &p_prev_transform, bool p_dynamic) {
	RendererRD::MeshStorage::TrackBSurfaceRanges ranges;
	if (!RendererRD::MeshStorage::get_singleton()->track_b_surface_get_ranges(p_mesh_surface, ranges) || ranges.lod0_meshlet_count == 0) {
		return false;
	}
	const int32_t material_id = materials.get_index(p_material);
	if (material_id == PrismTrackBMaterials::REJECTED) {
		return false;
	}

	GpuInstance instance = {};
	RendererRD::MaterialStorage::store_transform(p_transform, instance.world_from_local);
	RendererRD::MaterialStorage::store_transform(p_prev_transform, instance.prev_world_from_local);
	instance.meshlet_offset = ranges.meshlet_offset;
	// Full detail only, until culling picks a level per part of the surface.
	instance.meshlet_count = ranges.lod0_meshlet_count;
	instance.vertex_base = ranges.vertex_offset;
	instance.material_id = uint32_t(material_id);

	const uint32_t material_flags = materials.get_materials()[material_id].flags;
	instance.flags = INSTANCE_FLAG_VISIBLE;
	instance.flags |= (material_flags & PrismTrackBMaterials::FLAG_DOUBLE_SIDED) ? INSTANCE_FLAG_TWO_SIDED : 0;
	instance.flags |= (material_flags & PrismTrackBMaterials::FLAG_ALPHA_TEST) ? INSTANCE_FLAG_ALPHA_TEST : 0;
	instance.flags |= p_dynamic ? INSTANCE_FLAG_DYNAMIC : 0;

	instances.push_back(instance);
	sources.push_back({ p_mesh, p_surface_index, p_material });
	return true;
}

String PrismTrackBScene::to_json() const {
	Array instance_array;
	for (uint32_t i = 0; i < instances.size(); i++) {
		Dictionary entry;
		entry["mesh"] = id(sources[i].mesh);
		entry["surface"] = sources[i].surface_index;
		entry["material"] = id(sources[i].material);
		entry["bytes"] = hex(&instances[i], sizeof(GpuInstance));
		instance_array.push_back(entry);
	}

	Array material_array;
	for (const PrismTrackBMaterials::GpuPbrMaterial &material : materials.get_materials()) {
		material_array.push_back(hex(&material, sizeof(material)));
	}

	Array texture_array;
	for (const PrismTrackBMaterials::TextureSlot &slot : materials.get_texture_slots()) {
		Dictionary entry;
		entry["texture"] = id(slot.texture);
		entry["filter"] = slot.filter;
		entry["repeat"] = slot.repeat;
		texture_array.push_back(entry);
	}

	Dictionary dump;
	dump["instances"] = instance_array;
	dump["materials"] = material_array;
	dump["textures"] = texture_array;
	return JSON::stringify(dump, "", false);
}
