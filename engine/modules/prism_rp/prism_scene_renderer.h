#pragma once

#include "servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h"

// The Forward+ renderer with Track B's hooks (engine patch 0007) filled in. With Track B dormant it renders exactly
// like the stock renderer. With it active, Track B takes every render it can handle, and Forward+ keeps the rest.
// No surface is claimed until meshes carry meshlets, so for now those renders come out stock as well.
class PrismSceneRenderer : public RendererSceneRenderImplementation::RenderForwardClustered {
public:
	explicit PrismSceneRenderer(bool p_track_b_enabled);

protected:
	bool _track_b_begin_render(RenderDataRD *p_render_data) override;

private:
	const bool track_b_enabled;
	// The render thread is the only caller, so these need no lock.
	bool reported_taking = false;
	bool reported_leaving = false;

	static const char *_ineligible_reason(const RenderDataRD *p_render_data);
};
