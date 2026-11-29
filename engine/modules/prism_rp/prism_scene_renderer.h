#pragma once

#include "prism_track_b_scene.h"

#include "servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h"

// The Forward+ renderer with Track B's hooks (engine patch 0007) filled in. With Track B dormant it renders exactly
// like the stock renderer. With it active, Track B takes every render it can handle and owns the surfaces it can
// draw: a mesh's own surface with baked meshlets and a material GpuPbrMaterial holds. Forward+ keeps the rest. Track
// B doesn't draw yet, so with it active the surfaces it owns are missing from the picture.
class PrismSceneRenderer : public RendererSceneRenderImplementation::RenderForwardClustered {
public:
	// A non-empty p_dump_path makes every render write Track B's packed buffers there whenever they change.
	PrismSceneRenderer(bool p_track_b_enabled, const String &p_dump_path);

protected:
	bool _track_b_begin_render(RenderDataRD *p_render_data) override;
	bool _track_b_claim_surface(GeometryInstanceForwardClustered *p_instance, GeometryInstanceSurfaceDataCache *p_surface) override;
	void _track_b_render_geometry(RenderDataRD *p_render_data) override;

private:
	const bool track_b_enabled;
	const String dump_path;
	// The render thread is the only caller, so these need no lock.
	bool reported_taking = false;
	bool reported_leaving = false;
	PrismTrackBScene track_b_scene;
	String last_dump;

	static const char *_ineligible_reason(const RenderDataRD *p_render_data);
	static RID _surface_material(const GeometryInstanceForwardClustered *p_instance, uint32_t p_surface_index);
	void _write_dump();
};
