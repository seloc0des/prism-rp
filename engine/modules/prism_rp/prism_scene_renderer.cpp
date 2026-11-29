#include "prism_scene_renderer.h"

#include "core/io/file_access.h"
#include "core/string/print_string.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"

// The compositor creates mesh storage before the scene renderer, so this runs before any mesh loads.
PrismSceneRenderer::PrismSceneRenderer(const Options &p_options) :
		options(p_options) {
	if (options.track_b_enabled) {
		RendererRD::MeshStorage::get_singleton()->track_b_enable_uploads();
	}
	if (options.track_b_enabled && !options.dump_dir.is_empty()) {
		print_line(vformat("[Prism RP] Track B writes its packed buffers to %s.", options.dump_dir));
	}
}

// Forward+ calls this only for a view with its own render buffers, never for a reflection probe, and forces its
// depth pre-pass on whenever this returns true, so neither needs checking here.
const char *PrismSceneRenderer::_ineligible_reason(const RenderDataRD *p_render_data) {
	if (p_render_data->render_buffers->get_msaa_3d() != RSE::VIEWPORT_MSAA_DISABLED) {
		return "MSAA is on";
	}
	if (p_render_data->scene_data->view_count != 1) {
		return "it has more than one view";
	}
	// Forward+ swaps which faces it culls then; Track B's mesh shader decides facing from the instance alone.
	if (p_render_data->scene_data->cam_transform.basis.determinant() < 0) {
		return "its camera is mirrored";
	}
	return nullptr;
}

bool PrismSceneRenderer::_track_b_begin_render(RenderDataRD *p_render_data) {
	if (!options.track_b_enabled) {
		return false;
	}

	const Size2i size = p_render_data->render_buffers->get_internal_size();
	const char *reason = _ineligible_reason(p_render_data);
	if (reason == nullptr && !track_b_raster.initialize()) {
		reason = "its shaders don't compile";
	}
	if (reason != nullptr) {
		if (!reported_leaving) {
			print_line(vformat("[Prism RP] Track B left a %dx%d view to Forward+: %s.", size.x, size.y, reason));
			reported_leaving = true;
		}
		return false;
	}

	if (!reported_taking) {
		print_line(vformat("[Prism RP] Track B took a %dx%d view.", size.x, size.y));
		reported_taking = true;
	}
	track_b_scene.clear();
	return true;
}

// The material Forward+ draws a surface with before any next pass: the instance's override, then its override for
// the surface, then the mesh's own. RID() when there's none and Forward+ uses its default material.
RID PrismSceneRenderer::_surface_material(const GeometryInstanceForwardClustered *p_instance, uint32_t p_surface_index) {
	const RenderGeometryInstanceBase::Data *data = p_instance->data;
	if (data->material_override.is_valid()) {
		return data->material_override;
	}
	if (p_surface_index < uint32_t(data->surface_materials.size()) && data->surface_materials[p_surface_index].is_valid()) {
		return data->surface_materials[p_surface_index];
	}
	uint32_t surface_count = 0;
	const RID *materials = RendererRD::MeshStorage::get_singleton()->mesh_get_surface_count_and_materials(data->base, surface_count);
	return p_surface_index < surface_count ? materials[p_surface_index] : RID();
}

bool PrismSceneRenderer::_track_b_claim_surface(GeometryInstanceForwardClustered *p_instance, GeometryInstanceSurfaceDataCache *p_surface) {
	if (options.own_nothing) {
		return false;
	}
	// Instances Track B can't draw the way Forward+ does: MultiMesh and particles, skinned and blend-shape meshes
	// (those have a mesh instance), lightmapped ones, and those with a material overlay drawn over the surface.
	const RenderGeometryInstanceBase::Data *data = p_instance->data;
	if (data->base_type != RSE::INSTANCE_MESH || p_instance->mesh_instance.is_valid() || p_instance->lightmap_instance.is_valid() || data->material_overlay.is_valid()) {
		return false;
	}
	// Forward+ gives each material pass of a surface its own entry. Track B takes only the surface's own material,
	// opaque and without a next pass.
	const RID material = _surface_material(p_instance, p_surface->surface_index);
	if (material.is_null() || !(p_surface->flags & GeometryInstanceSurfaceDataCache::FLAG_PASS_OPAQUE) || p_surface->material->next_pass.is_valid() ||
			p_surface->material != RendererRD::MaterialStorage::get_singleton()->material_get_data(material, RendererRD::MaterialStorage::SHADER_TYPE_3D)) {
		return false;
	}
	return track_b_scene.add_surface(data->base, p_surface->surface_index, p_surface->surface, material, p_instance->transform, p_instance->prev_transform);
}

void PrismSceneRenderer::_track_b_render_geometry(RenderDataRD *p_render_data) {
	track_b_raster.render(p_render_data, track_b_scene, options.dump_dir);
	if (!options.dump_dir.is_empty()) {
		_write_dump();
	}
}

void PrismSceneRenderer::_track_b_render_shading(RenderDataRD *p_render_data) {
	if (options.debug_view != PrismTrackBRaster::DEBUG_VIEW_OFF && !track_b_scene.get_instances().is_empty()) {
		track_b_raster.render_debug_view(p_render_data, options.debug_view);
	}
}

void PrismSceneRenderer::_write_dump() {
	const String dump = track_b_scene.to_json();
	if (dump == last_dump) {
		return;
	}
	last_dump = dump;
	const String path = options.dump_dir.path_join("scene.json");
	Ref<FileAccess> file = FileAccess::open(path, FileAccess::WRITE);
	ERR_FAIL_COND_MSG(file.is_null(), vformat("[Prism RP] Can't write Track B's packed buffers to %s.", path));
	file->store_string(dump);
}
