#pragma once

#include "prism_track_b_rd.h"
#include "prism_track_b_scene.h"

#include "servers/rendering/renderer_rd/storage_rd/render_data_rd.h"
#include "servers/rendering/rendering_device.h"

// Track B's shading passes. At hook A, after the raster: bin the visibility buffer's pixels by material in 8x8 tiles,
// then write Forward+'s normal_roughness for them, so SSAO, SSIL, SSR and Lumina see Track B's surfaces. At hook B,
// after Forward+'s opaque pass: write their colour and velocity. The colour is a placeholder until Gate 4's lighting:
// the first directional light without shadows, flat ambient, emission and Forward+'s fog. Runs on the render thread.
class PrismTrackBShade {
public:
	// The layout and flags in addons/prism_rp/shaders/include/vis_shading_common.glsl.
	struct VisibilityShadeUBO {
		float view_proj[16];
		float prev_view_proj[16];
		float view[16];
		float camera_pos[4];
		float taa_jitter[4];
		float sun_dir_and_energy[4];
		float sun_color_and_specular[4];
		float ambient_and_emission[4];
		float fog_color_and_density[4];
		float fog_height_and_depth[4];
		float fog_params[4];
		uint32_t viewport_and_limits[4];
		uint32_t flags[4];
	};
	static_assert(sizeof(VisibilityShadeUBO) == 352);

	static constexpr uint32_t FLAG_FOG = 1 << 0;
	static constexpr uint32_t FLAG_DEPTH_FOG = 1 << 1;
	static constexpr uint32_t FLAG_VOLUMETRIC_FOG = 1 << 2;
	static constexpr uint32_t FLAG_FOG_LEGACY_BLENDING = 1 << 3;
	static constexpr uint32_t FLAG_SUN = 1 << 4;
	static constexpr uint32_t FLAG_MOTION_VECTORS = 1 << 5;
	static constexpr uint32_t FLAG_OPAQUE_ALPHA = 1 << 6;
	static constexpr uint32_t FLAG_COUNT = 1 << 7;
	static constexpr uint32_t FLAG_ORTHOGONAL = 1 << 8;

	// What the passes read from this frame's raster (PrismTrackBRaster's getters). Empty when the raster drew nothing,
	// and the passes skip.
	struct Inputs {
		RID vis_buffer;
		RID instances;
		RID materials;
	};

	~PrismTrackBShade();

	// Compiles the shaders on first use. False if they don't compile, and Track B can't draw.
	bool initialize();
	// Hook A. p_best_fit_normal is Forward+'s best_fit_normal texture, which its normal_roughness encoding reads. With
	// p_count, the passes count the pixels they cover, resolve and shade, for shade() to dump.
	void resolve(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, const Inputs &p_inputs, RID p_best_fit_normal, bool p_count);
	// Hook B. A non-empty p_dump_dir also writes Forward+'s colour, normal_roughness and velocity there for tests, read
	// back once the GPU has them, with the pixel counts when resolve() counted. It writes them with Track B owning
	// nothing too, so a test has Forward+'s own to compare with.
	void shade(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, const Inputs &p_inputs, const String &p_dump_dir);

private:
	using Buffer = PrismTrackBRD::Buffer;

	bool initialized = false;
	bool failed = false;

	RID classify_shader;
	RID classify_pipeline;
	RID resolve_shader;
	RID resolve_pipeline;
	RID shade_shader;
	RID shade_pipeline;
	RID dump_shader;
	RID dump_pipeline;

	Buffer work_items;
	RID dispatch_buffer;
	// dispatch_buffer's group counts, copied there once the classify pass has written them, for the indirect
	// dispatches. Those passes also bind dispatch_buffer as storage to read the work item count, and Godot's render
	// graph keeps one usage per buffer in a compute list, so an indirect read of dispatch_buffer itself would go
	// without its barrier and race the classify pass.
	RID indirect_buffer;
	RID counter_buffer;
	RID ubos[2]; // Hook A's passes, then hook B's.
	RID no_velocity; // Bound when Forward+ has no velocity buffer this frame; the shader leaves it alone.
	VisibilityShadeUBO ubo = {};
	bool counting = false;

	// Tests only: RGBA32F copies of the textures to read back, which Forward+ creates without copy-from usage.
	Size2i dump_size;
	RID dump_textures[3];

	void _fill_ubo(const RenderDataRD *p_render_data, uint32_t p_max_work_items, bool p_count);
	void _fill_lighting(const RenderDataRD *p_render_data);
	void _dispatch_on_work_items(RID p_pipeline, RID p_set);
	void _dump(RenderDataRD *p_render_data, const String &p_dump_dir);
};
