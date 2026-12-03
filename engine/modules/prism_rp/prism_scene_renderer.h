#pragma once

#include "prism_track_b_raster.h"
#include "prism_track_b_scene.h"
#include "prism_track_b_shade.h"

#include "servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h"

// The Forward+ renderer with Track B's hooks (engine patch 0007) filled in. With Track B dormant it renders exactly
// like the stock renderer. With it active, Track B takes every render it can handle and owns the surfaces it can
// draw: a mesh's own surface with baked meshlets and a material GpuPbrMaterial holds. It culls and draws them into its
// visibility buffer and Forward+'s depth, writes their normal_roughness after the depth pre-pass and their colour and
// velocity after the opaque pass, and Forward+ keeps the rest. The colour is placeholder shading until Gate 4's.
class PrismSceneRenderer : public RendererSceneRenderImplementation::RenderForwardClustered {
public:
	struct Options {
		bool track_b_enabled = false;
		// For tests: every render writes Track B's packed buffers here whenever they change, with the visibility
		// buffer, the depth, the visible lists, Forward+'s colour, normal_roughness and velocity, and the shading
		// passes' pixel counts as the GPU produces them.
		String dump_dir;
		// For tests: Track B stays active but owns no surface, so Forward+ draws them all.
		bool own_nothing = false;
		// Off for tests and comparisons: Track B draws every surface at full detail instead of its cluster LOD cut.
		bool lod = true;
		PrismTrackBRaster::DebugView debug_view = PrismTrackBRaster::DEBUG_VIEW_OFF;
	};

	explicit PrismSceneRenderer(const Options &p_options);

protected:
	bool _track_b_begin_render(RenderDataRD *p_render_data) override;
	bool _track_b_claim_surface(GeometryInstanceForwardClustered *p_instance, GeometryInstanceSurfaceDataCache *p_surface) override;
	void _track_b_render_geometry(RenderDataRD *p_render_data) override;
	void _track_b_render_shading(RenderDataRD *p_render_data) override;

private:
	const Options options;
	// The render thread is the only caller, so these need no lock.
	bool reported_taking = false;
	bool reported_leaving = false;
	PrismTrackBScene track_b_scene;
	PrismTrackBRaster track_b_raster;
	PrismTrackBShade track_b_shade;
	bool track_b_drew = false; // This render's raster drew, so its visibility buffer is this frame's.
	String last_dump;

	static const char *_ineligible_reason(const RenderDataRD *p_render_data);
	PrismTrackBShade::Inputs _shade_inputs(RenderDataRD *p_render_data) const;
	static RID _surface_material(const GeometryInstanceForwardClustered *p_instance, uint32_t p_surface_index);
	void _write_dump();
};
