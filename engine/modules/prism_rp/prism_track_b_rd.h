#pragma once

#include "prism_track_b_materials.h"

#include "core/math/projection.h"
#include "core/templates/pair.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_data_rd.h"
#include "servers/rendering/rendering_device.h"

// The RenderingDevice plumbing Track B's raster and shading passes share. Render thread only.
namespace PrismTrackBRD {

struct Buffer {
	RID rid;
	uint32_t size = 0;
};

// One shader from embedded GLSL stages (prism_shaders.gen.h), by file name. RID() if a stage doesn't compile.
RID compile(const char *p_name, const LocalVector<Pair<RD::ShaderStage, const char *>> &p_stages);
// Grows r_buffer to at least p_size bytes. What it held is lost when it grows.
void ensure(Buffer &r_buffer, uint32_t p_size, BitField<RD::StorageBufferUsage> p_usage = 0);
void free_buffer(Buffer &r_buffer);

RID nearest_sampler();
RD::Uniform buffer_uniform(int p_binding, RID p_buffer);
// Sampled with the nearest sampler, clamped.
RD::Uniform sampled_uniform(int p_binding, RID p_texture);
// u_textures[PRISM_MAX_MATERIAL_TEXTURES]: each material texture with its filter and repeat, the unused slots white.
RD::Uniform material_textures(int p_binding, const PrismTrackBMaterials &p_materials, const RendererRD::MaterialStorage::Samplers &p_samplers);

// The view-projection Forward+ draws the main view with (RenderSceneDataRD::update_ubo), this frame's TAA jitter
// included, and last frame's with its own.
void view_projections(const RenderSceneDataRD *p_scene, Projection &r_view_proj, Projection &r_prev_view_proj);

void write_file(const Vector<uint8_t> &p_data, const String &p_path);
// Writes a test readback as <p_dir>/<p_name>.bin and logs the frame it came from in readbacks.log, so a test can tell
// which frame each file holds.
void write_readback(const Vector<uint8_t> &p_data, const String &p_dir, const String &p_name, uint64_t p_frame);
// The timestamps prism_telemetry pairs up, one pair per pass.
void begin_pass(const String &p_name);
void end_pass();

} // namespace PrismTrackBRD
