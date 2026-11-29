#include "prism_scene_renderer.h"

#include "core/string/print_string.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"

// The compositor creates mesh storage before the scene renderer, so this runs before any mesh loads.
PrismSceneRenderer::PrismSceneRenderer(bool p_track_b_enabled) :
		track_b_enabled(p_track_b_enabled) {
	if (track_b_enabled) {
		RendererRD::MeshStorage::get_singleton()->track_b_enable_uploads();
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
	return nullptr;
}

bool PrismSceneRenderer::_track_b_begin_render(RenderDataRD *p_render_data) {
	if (!track_b_enabled) {
		return false;
	}

	const Size2i size = p_render_data->render_buffers->get_internal_size();
	const char *reason = _ineligible_reason(p_render_data);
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
	return true;
}
