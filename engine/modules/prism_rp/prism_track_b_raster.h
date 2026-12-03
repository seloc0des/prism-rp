#pragma once

#include "prism_track_b_rd.h"
#include "prism_track_b_scene.h"

#include "core/templates/hash_map.h"
#include "servers/rendering/renderer_rd/storage_rd/render_buffer_custom_data_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_data_rd.h"
#include "servers/rendering/rendering_device.h"

// What Track B keeps per viewport: the visibility buffer it draws into, and the Hi-Z pyramid of Forward+'s depth that
// the next frame's first culling phase tests against.
class PrismTrackBRasterBuffers : public RenderBufferCustomDataRD {
	GDCLASS(PrismTrackBRasterBuffers, RenderBufferCustomDataRD);

public:
	Size2i size;
	RID vis_buffer; // R32G32_UINT, the payloads in visibility_common.glsl.
	RID hi_z; // R32_SFLOAT with every mip.
	LocalVector<RID> hi_z_mips; // A one-mip view of each level.
	bool hi_z_valid = false; // Holds a finished frame's depth.
	// Tests only: a copy of the depth to read back. Reading the pyramid itself would leave it in a copy's state, which
	// Godot's render graph carries wrongly into the next frame's per-mip writes.
	RID depth_copy;

	void configure(RenderSceneBuffersRD *p_render_buffers) override;
	void free_data() override;
	~PrismTrackBRasterBuffers() override { free_data(); }
};

// Track B's geometry pass (hook A, after Forward+'s depth pre-pass): two-phase meshlet culling against the Hi-Z pyramid,
// mesh-shader raster of the opaque and alpha-tested lists into the visibility buffer and Forward+'s depth, and the Hi-Z
// rebuilt after each phase. Runs on the render thread.
class PrismTrackBRaster {
public:
	// The layouts in addons/prism_rp/shaders/include/visibility_common.glsl and the shaders' push constants.
	struct VisibilityCullUBO {
		float view_proj[16];
		float prev_view_proj[16];
		float camera_pos_and_near[4];
		float frustum_planes[6][4];
		uint32_t hiz_mip_count;
		uint32_t chunk_count;
		uint32_t max_visible_meshlets;
		uint32_t max_false_negatives;
		uint32_t cull_pass_mode;
		uint32_t enable_frustum_cull;
		uint32_t enable_cone_cull;
		uint32_t enable_hiz_cull;
		float viewport_size[2];
		uint32_t lod_mode;
		float lod_scale;
	};
	static_assert(sizeof(VisibilityCullUBO) == 288);

	struct HiZPushConstants {
		int32_t src_size[2];
		int32_t dst_size[2];
		uint32_t mode;
		uint32_t src_mip;
	};
	static_assert(sizeof(HiZPushConstants) == 24);

	struct DebugViewPushConstants {
		uint32_t size[2];
		uint32_t mode;
		uint32_t pad;
	};
	static_assert(sizeof(DebugViewPushConstants) == 16);

	// VisibilityCullUBO::lod_mode, PRISM_LOD_* in visibility_common.glsl.
	enum LodMode : uint32_t {
		LOD_OFF,
		LOD_PERSPECTIVE,
		LOD_ORTHOGRAPHIC,
	};

	enum DebugView {
		DEBUG_VIEW_OFF,
		DEBUG_VIEW_INSTANCES,
		DEBUG_VIEW_MESHLETS,
		DEBUG_VIEW_LOD, // each meshlet's LOD level
	};

	~PrismTrackBRaster();

	// Compiles the shaders on first use. False if they don't compile, and Track B can't draw.
	bool initialize();
	// Culls and draws every instance in p_scene. False when it drew nothing, so the visibility buffer and the uploaded
	// instances don't belong to this frame. A non-empty p_dump_dir also writes the visibility buffer, the depth and each
	// phase's visible lists there for tests, read back once the GPU has them.
	// p_lod false draws every surface at full detail instead of the cluster LOD cut for the view.
	bool render(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, bool p_lod, const String &p_dump_dir);
	// After Forward+'s opaque pass: colours the pixels Track B drew by instance or meshlet.
	void render_debug_view(RenderDataRD *p_render_data, DebugView p_view);

	// What the shading passes read: this view's visibility buffer, and the instances and materials render() uploaded.
	RID get_vis_buffer(RenderSceneBuffersRD *p_render_buffers) const { return _get_buffers(p_render_buffers)->vis_buffer; }
	RID get_instance_buffer() const { return instance_buffer.rid; }
	RID get_material_buffer() const { return material_buffer.rid; }

private:
	using Buffer = PrismTrackBRD::Buffer;

	bool initialized = false;
	bool failed = false;

	RID cull_shader;
	RID cull_pipeline;
	RID hi_z_shader;
	RID hi_z_pipeline;
	RID debug_shader;
	RID debug_pipeline;
	RID raster_shaders[2]; // Opaque, then alpha-tested.
	HashMap<RD::FramebufferFormatID, RID> raster_pipelines[2];

	Buffer instance_buffer;
	Buffer material_buffer;
	Buffer chunk_buffer;
	Buffer false_negative_buffer;
	Buffer visible_buffer;
	Buffer draw_buffer;
	RID counter_buffer;
	RID mesh_task_buffer;
	RID cull_ubos[2]; // One per phase.
	LocalVector<uint32_t> chunks;

	RID _raster_pipeline(uint32_t p_masked, RD::FramebufferFormatID p_format);
	Ref<PrismTrackBRasterBuffers> _get_buffers(RenderSceneBuffersRD *p_render_buffers) const;

	void _fill_ubo(const RenderDataRD *p_render_data, uint32_t p_phase, uint32_t p_chunks, uint32_t p_candidates, uint32_t p_hi_z_mips, bool p_hi_z,
			bool p_lod) const;
	void _reset_lists(bool p_keep_false_negatives);
	void _cull(uint32_t p_phase, RID p_hi_z, uint32_t p_chunks, uint32_t p_candidates, const RendererRD::MeshStorage::TrackBBuffers &p_geometry);
	void _draw(RID p_framebuffer, bool p_clear, RID p_opaque_set, RID p_masked_set);
	void _build_hi_z(RID p_depth, const PrismTrackBRasterBuffers &p_buffers);
	void _read_back(RID p_buffer, const String &p_path);
	void _dump(PrismTrackBRasterBuffers &p_buffers, RID p_depth, uint32_t p_candidates, const RenderDataRD *p_render_data, bool p_lod, const String &p_dump_dir);
};
