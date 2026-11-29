#include "prism_track_b_raster.h"

#include "prism_shaders.gen.h"

#include "core/io/file_access.h"
#include "core/io/json.h"
#include "core/object/callable_mp.h"
#include "core/variant/dictionary.h"
#include "servers/rendering/renderer_rd/framebuffer_cache_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

#define RB_PRISM_TRACK_B SNAME("prism_track_b")

namespace {

using Instance = PrismTrackBScene::GpuInstance;
using Material = PrismTrackBMaterials::GpuPbrMaterial;

constexpr uint32_t CULL_GROUP_SIZE = 64;
constexpr uint32_t IMAGE_GROUP_SIZE = 8;
constexpr uint32_t MAX_GROUPS = 65535;
// vis_cull_meshlets's b_counters, and one VkDrawMeshTasksIndirectCommandEXT per list in b_mesh_tasks_cmd.
constexpr uint32_t COUNTER_OPAQUE = 0;
constexpr uint32_t COUNTER_MASKED = 2;
constexpr uint32_t COUNTERS_SIZE = 16;
constexpr uint32_t MESH_TASK_COMMAND_SIZE = 12;
constexpr uint32_t VISIBLE_MESHLET_SIZE = 8;
constexpr uint32_t DRAW_COMMAND_SIZE = 16;

// The visibility buffer's empty payload, PRISM_VIS_PAYLOAD_EMPTY. RD hands clear colours to the driver as raw bits, so an
// all-ones integer clear is a float with every bit set.
Color empty_payload() {
	const uint32_t ones = 0xFFFFFFFF;
	float value;
	memcpy(&value, &ones, sizeof(value));
	return Color(value, value, value, value);
}

RID nearest_sampler() {
	return RendererRD::MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
}

RD::Uniform buffer_uniform(int p_binding, RID p_buffer) {
	return RD::Uniform(RD::UNIFORM_TYPE_STORAGE_BUFFER, p_binding, p_buffer);
}

RD::Uniform sampled_uniform(int p_binding, RID p_texture) {
	return RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, p_binding, Vector<RID>({ nearest_sampler(), p_texture }));
}

void write_file(const Vector<uint8_t> &p_data, const String &p_path) {
	Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::WRITE);
	ERR_FAIL_COND_MSG(file.is_null(), vformat("[Prism RP] Can't write %s.", p_path));
	file->store_buffer(p_data);
}

// Every frame's counters, one line per phase, so a test can find the frame where something changed.
void append_counters(const Vector<uint8_t> &p_data, const String &p_path, int p_phase) {
	Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::READ_WRITE);
	if (file.is_null()) {
		file = FileAccess::open(p_path, FileAccess::WRITE);
	}
	ERR_FAIL_COND_MSG(file.is_null() || p_data.size() < int(COUNTERS_SIZE), vformat("[Prism RP] Can't write %s.", p_path));
	const uint32_t *counters = reinterpret_cast<const uint32_t *>(p_data.ptr());
	file->seek_end();
	file->store_string(vformat("phase%d %d %d %d\n", p_phase, counters[COUNTER_OPAQUE], counters[1], counters[COUNTER_MASKED]));
}

// The timestamps prism_telemetry pairs up, one per pass.
void begin_pass(const char *p_name, uint32_t p_phase) {
	RD::get_singleton()->capture_timestamp(vformat("prism_begin:%s_%d", p_name, p_phase + 1));
}

void end_pass() {
	RD::get_singleton()->capture_timestamp("prism_end:");
}

struct StageOrder {
	bool operator()(const RD::ShaderStageSPIRVData &p_a, const RD::ShaderStageSPIRVData &p_b) const {
		return p_a.shader_stage < p_b.shader_stage;
	}
};

} // namespace

void PrismTrackBRasterBuffers::configure(RenderSceneBuffersRD *p_render_buffers) {
	free_data();
	RD *rd = RD::get_singleton();
	size = p_render_buffers->get_internal_size();

	RD::TextureFormat format;
	format.format = RD::DATA_FORMAT_R32G32_UINT;
	format.width = size.x;
	format.height = size.y;
	format.usage_bits = RD::TEXTURE_USAGE_COLOR_ATTACHMENT_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
	vis_buffer = rd->texture_create(format, RD::TextureView());
	rd->set_resource_name(vis_buffer, "Prism Track B visibility buffer");

	// Vulkan's full chain, down to 1x1, which is what is_hiz_occluded expects.
	uint32_t mips = 1;
	while ((MAX(size.x, size.y) >> mips) > 0) {
		mips++;
	}
	format.format = RD::DATA_FORMAT_R32_SFLOAT;
	format.mipmaps = mips;
	format.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
	hi_z = rd->texture_create(format, RD::TextureView());
	rd->set_resource_name(hi_z, "Prism Track B Hi-Z");
	for (uint32_t level = 0; level < mips; level++) {
		hi_z_mips.push_back(rd->texture_create_shared_from_slice(RD::TextureView(), hi_z, 0, level, 1, RD::TEXTURE_SLICE_2D));
	}
}

void PrismTrackBRasterBuffers::free_data() {
	RD *rd = RD::get_singleton();
	for (const RID &mip : hi_z_mips) {
		rd->free_rid(mip);
	}
	hi_z_mips.clear();
	if (depth_copy.is_valid()) {
		rd->free_rid(depth_copy);
		depth_copy = RID();
	}
	if (hi_z.is_valid()) {
		rd->free_rid(hi_z);
		hi_z = RID();
	}
	if (vis_buffer.is_valid()) {
		rd->free_rid(vis_buffer);
		vis_buffer = RID();
	}
	hi_z_valid = false;
}

PrismTrackBRaster::~PrismTrackBRaster() {
	RD *rd = RD::get_singleton();
	for (Buffer *buffer : { &instance_buffer, &material_buffer, &candidate_buffer, &false_negative_buffer, &visible_buffer, &draw_buffer }) {
		if (buffer->rid.is_valid()) {
			rd->free_rid(buffer->rid);
		}
	}
	// Freeing a shader frees its pipelines.
	for (const RID &rid : { counter_buffer, mesh_task_buffer, cull_ubos[0], cull_ubos[1], cull_shader, hi_z_shader, debug_shader, raster_shaders[0], raster_shaders[1] }) {
		if (rid.is_valid()) {
			rd->free_rid(rid);
		}
	}
}

RID PrismTrackBRaster::_compile(const char *p_name, const LocalVector<Pair<RD::ShaderStage, const char *>> &p_stages) {
	RD *rd = RD::get_singleton();
	Vector<RD::ShaderStageSPIRVData> stages;
	for (const Pair<RD::ShaderStage, const char *> &stage : p_stages) {
		const PrismEmbeddedShader *embedded = nullptr;
		for (const PrismEmbeddedShader &shader : PRISM_EMBEDDED_SHADERS) {
			if (strcmp(shader.name, stage.second) == 0) {
				embedded = &shader;
			}
		}
		ERR_FAIL_NULL_V_MSG(embedded, RID(), vformat("[Prism RP] %s isn't among the embedded shaders.", stage.second));

		String error;
		RD::ShaderStageSPIRVData data;
		data.shader_stage = stage.first;
		data.spirv = rd->shader_compile_spirv_from_source(stage.first, String::utf8(embedded->source), RD::SHADER_LANGUAGE_GLSL, &error);
		ERR_FAIL_COND_V_MSG(data.spirv.is_empty(), RID(), vformat("[Prism RP] %s doesn't compile: %s", stage.second, error));
		stages.push_back(data);
	}
	// In stage order, as RDShaderSPIRV hands them over: lavapipe fails to create a pipeline from a shader whose mesh
	// stage comes before its fragment stage.
	stages.sort_custom<StageOrder>();
	return rd->shader_create_from_spirv(stages, p_name);
}

bool PrismTrackBRaster::initialize() {
	if (initialized || failed) {
		return initialized;
	}
	RD *rd = RD::get_singleton();
	cull_shader = _compile("Prism Track B cull", { { RD::SHADER_STAGE_COMPUTE, "vis_cull_meshlets.comp.glsl" } });
	hi_z_shader = _compile("Prism Track B Hi-Z", { { RD::SHADER_STAGE_COMPUTE, "vis_hi_z_build.comp.glsl" } });
	debug_shader = _compile("Prism Track B debug view", { { RD::SHADER_STAGE_COMPUTE, "vis_debug_view.comp.glsl" } });
	raster_shaders[0] = _compile("Prism Track B raster", { { RD::SHADER_STAGE_MESH, "vis_raster.mesh.glsl" }, { RD::SHADER_STAGE_FRAGMENT, "vis_raster_ms.frag.glsl" } });
	raster_shaders[1] = _compile("Prism Track B masked raster", { { RD::SHADER_STAGE_MESH, "vis_raster_masked.mesh.glsl" }, { RD::SHADER_STAGE_FRAGMENT, "vis_raster_ms_masked.frag.glsl" } });
	if (cull_shader.is_null() || hi_z_shader.is_null() || debug_shader.is_null() || raster_shaders[0].is_null() || raster_shaders[1].is_null()) {
		failed = true;
		return false;
	}

	cull_pipeline = rd->compute_pipeline_create(cull_shader);
	hi_z_pipeline = rd->compute_pipeline_create(hi_z_shader);
	debug_pipeline = rd->compute_pipeline_create(debug_shader);
	counter_buffer = rd->storage_buffer_create(COUNTERS_SIZE);
	mesh_task_buffer = rd->storage_buffer_create(2 * MESH_TASK_COMMAND_SIZE, {}, RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
	for (RID &ubo : cull_ubos) {
		ubo = rd->uniform_buffer_create(sizeof(VisibilityCullUBO));
	}
	initialized = true;
	return true;
}

void PrismTrackBRaster::_ensure(Buffer &r_buffer, uint32_t p_size, BitField<RD::StorageBufferUsage> p_usage) {
	if (r_buffer.rid.is_valid() && r_buffer.size >= p_size) {
		return;
	}
	RD *rd = RD::get_singleton();
	if (r_buffer.rid.is_valid()) {
		rd->free_rid(r_buffer.rid);
	}
	r_buffer.size = MAX(MAX(p_size, r_buffer.size * 2), 1024u);
	r_buffer.rid = rd->storage_buffer_create(r_buffer.size, {}, p_usage);
}

RID PrismTrackBRaster::_raster_pipeline(uint32_t p_masked, RD::FramebufferFormatID p_format) {
	if (const RID *pipeline = raster_pipelines[p_masked].getptr(p_format)) {
		return *pipeline;
	}
	// Reverse-Z, drawn over Forward+'s pre-pass depth. Faces are culled per primitive in the mesh shader.
	RD::PipelineDepthStencilState depth;
	depth.enable_depth_test = true;
	depth.enable_depth_write = true;
	depth.depth_compare_operator = RD::COMPARE_OP_GREATER_OR_EQUAL;
	const RID pipeline = RD::get_singleton()->render_pipeline_create(raster_shaders[p_masked], p_format, RD::INVALID_ID, RD::RENDER_PRIMITIVE_TRIANGLES,
			RD::PipelineRasterizationState(), RD::PipelineMultisampleState(), depth, RD::PipelineColorBlendState::create_disabled());
	raster_pipelines[p_masked].insert(p_format, pipeline);
	return pipeline;
}

Ref<PrismTrackBRasterBuffers> PrismTrackBRaster::_get_buffers(RenderSceneBuffersRD *p_render_buffers) const {
	if (p_render_buffers->has_custom_data(RB_PRISM_TRACK_B)) {
		return p_render_buffers->get_custom_data(RB_PRISM_TRACK_B);
	}
	Ref<PrismTrackBRasterBuffers> buffers;
	buffers.instantiate();
	buffers->configure(p_render_buffers);
	p_render_buffers->set_custom_data(RB_PRISM_TRACK_B, buffers);
	return buffers;
}

// The view-projection Forward+ draws the main view with (RenderSceneDataRD::update_ubo), and last frame's.
void PrismTrackBRaster::_fill_ubo(const RenderDataRD *p_render_data, uint32_t p_phase, uint32_t p_candidates, uint32_t p_hi_z_mips, bool p_hi_z) const {
	const RenderSceneDataRD *scene = p_render_data->scene_data;
	const Projection view_proj = scene->get_cam_projection() * Projection(scene->cam_transform.affine_inverse());
	Projection prev_correction;
	prev_correction.set_depth_correction(true);
	prev_correction.add_jitter_offset(scene->prev_taa_jitter);
	const Projection prev_view_proj = prev_correction * scene->prev_cam_projection * Projection(scene->prev_cam_transform.affine_inverse());

	VisibilityCullUBO ubo = {};
	RendererRD::MaterialStorage::store_camera(view_proj, ubo.view_proj);
	RendererRD::MaterialStorage::store_camera(prev_view_proj, ubo.prev_view_proj);
	const Vector3 camera = scene->cam_transform.origin;
	ubo.camera_pos_and_near[0] = camera.x;
	ubo.camera_pos_and_near[1] = camera.y;
	ubo.camera_pos_and_near[2] = camera.z;
	ubo.camera_pos_and_near[3] = scene->z_near;

	// Inward planes of Vulkan's reverse-Z clip volume, -w <= x, y <= w and 0 <= z <= w, from the matrix's rows.
	Vector4 rows[4];
	for (int r = 0; r < 4; r++) {
		rows[r] = Vector4(view_proj.columns[0][r], view_proj.columns[1][r], view_proj.columns[2][r], view_proj.columns[3][r]);
	}
	const Vector4 planes[6] = { rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1], rows[3] - rows[2], rows[2] };
	for (int i = 0; i < 6; i++) {
		const Vector4 plane = planes[i] / Vector3(planes[i].x, planes[i].y, planes[i].z).length();
		ubo.frustum_planes[i][0] = plane.x;
		ubo.frustum_planes[i][1] = plane.y;
		ubo.frustum_planes[i][2] = plane.z;
		ubo.frustum_planes[i][3] = plane.w;
	}

	// Every candidate fits in either list, and in the false negatives, so nothing is ever dropped.
	ubo.hiz_mip_count = p_hi_z_mips;
	ubo.total_candidate_count = p_candidates;
	ubo.max_visible_meshlets = p_candidates;
	ubo.max_false_negatives = p_candidates;
	ubo.cull_pass_mode = p_phase;
	ubo.enable_frustum_cull = 1;
	// The normal-cone test looks along the ray from the camera to each meshlet, which only a perspective view has.
	ubo.enable_cone_cull = scene->cam_orthogonal ? 0 : 1;
	ubo.enable_hiz_cull = p_hi_z ? 1 : 0;
	RD::get_singleton()->buffer_update(cull_ubos[p_phase], 0, sizeof(ubo), &ubo);
}

// Empties both visible lists. The first phase also empties the false negatives; the second reads them.
void PrismTrackBRaster::_reset_lists(bool p_keep_false_negatives) {
	RD *rd = RD::get_singleton();
	if (p_keep_false_negatives) {
		const uint32_t zero = 0;
		rd->buffer_update(counter_buffer, COUNTER_OPAQUE * 4, 4, &zero);
		rd->buffer_update(counter_buffer, COUNTER_MASKED * 4, 4, &zero);
	} else {
		rd->buffer_clear(counter_buffer, 0, COUNTERS_SIZE);
	}
	const uint32_t commands[6] = { 0, 1, 1, 0, 1, 1 };
	rd->buffer_update(mesh_task_buffer, 0, sizeof(commands), commands);
}

void PrismTrackBRaster::_cull(uint32_t p_phase, RID p_hi_z, uint32_t p_candidates, const RendererRD::MeshStorage::TrackBBuffers &p_geometry) {
	RD *rd = RD::get_singleton();
	const RID set = UniformSetCacheRD::get_singleton()->get_cache(cull_shader, 0,
			RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, cull_ubos[p_phase]),
			buffer_uniform(1, p_geometry.meshlets),
			buffer_uniform(2, instance_buffer.rid),
			buffer_uniform(3, candidate_buffer.rid),
			buffer_uniform(4, false_negative_buffer.rid),
			buffer_uniform(5, visible_buffer.rid),
			buffer_uniform(6, draw_buffer.rid),
			buffer_uniform(7, counter_buffer),
			buffer_uniform(8, mesh_task_buffer),
			sampled_uniform(9, p_hi_z));
	const RD::ComputeListID list = rd->compute_list_begin();
	rd->compute_list_bind_compute_pipeline(list, cull_pipeline);
	rd->compute_list_bind_uniform_set(list, set, 0);
	// The second phase reads its count from the GPU and leaves the rest of the groups idle.
	rd->compute_list_dispatch(list, (p_candidates + CULL_GROUP_SIZE - 1) / CULL_GROUP_SIZE, 1, 1);
	rd->compute_list_end();
}

void PrismTrackBRaster::_draw(RID p_framebuffer, bool p_clear, RID p_opaque_set, RID p_masked_set) {
	RD *rd = RD::get_singleton();
	const RD::FramebufferFormatID format = rd->framebuffer_get_format(p_framebuffer);
	Vector<Color> clear_colors;
	clear_colors.push_back(empty_payload());
	const RD::DrawListID list = rd->draw_list_begin(p_framebuffer, p_clear ? RD::DRAW_CLEAR_COLOR_0 : RD::DRAW_DEFAULT_ALL, clear_colors);
	const RID sets[2] = { p_opaque_set, p_masked_set };
	for (uint32_t masked = 0; masked < 2; masked++) {
		rd->draw_list_bind_render_pipeline(list, _raster_pipeline(masked, format));
		rd->draw_list_bind_uniform_set(list, sets[masked], 0);
		rd->draw_list_draw_mesh_tasks_indirect(list, mesh_task_buffer, masked * MESH_TASK_COMMAND_SIZE, 1, MESH_TASK_COMMAND_SIZE);
	}
	rd->draw_list_end();
}

// Mip 0 copies the depth, and each mip after it keeps the farthest depth of the 2x2 below it. One compute list per
// mip, since each reads what the one before it wrote.
void PrismTrackBRaster::_build_hi_z(RID p_depth, const PrismTrackBRasterBuffers &p_buffers) {
	RD *rd = RD::get_singleton();
	Size2i source_size = p_buffers.size;
	for (uint32_t level = 0; level < p_buffers.hi_z_mips.size(); level++) {
		const Size2i size(MAX(p_buffers.size.x >> level, 1), MAX(p_buffers.size.y >> level, 1));
		const RID set = UniformSetCacheRD::get_singleton()->get_cache(hi_z_shader, 0,
				sampled_uniform(0, level == 0 ? p_depth : p_buffers.hi_z_mips[level - 1]),
				RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 1, p_buffers.hi_z_mips[level]));
		// The source is a one-mip view, so the shader reads its mip 0.
		const HiZPushConstants push_constants = { { source_size.x, source_size.y }, { size.x, size.y }, level == 0 ? 0u : 1u, 0 };
		const RD::ComputeListID list = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(list, hi_z_pipeline);
		rd->compute_list_bind_uniform_set(list, set, 0);
		rd->compute_list_set_push_constant(list, &push_constants, sizeof(push_constants));
		rd->compute_list_dispatch(list, (size.x + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, (size.y + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, 1);
		rd->compute_list_end();
		source_size = size;
	}
}

void PrismTrackBRaster::_read_back(RID p_buffer, const String &p_path) {
	RD::get_singleton()->buffer_get_data_async(p_buffer, callable_mp_static(&write_file).bind(p_path));
}

void PrismTrackBRaster::render(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, const String &p_dump_dir) {
	if (!initialized) {
		return;
	}
	RD *rd = RD::get_singleton();
	RenderSceneBuffersRD *render_buffers = p_render_data->render_buffers.ptr();
	const RID depth = render_buffers->get_depth_texture();
	const LocalVector<Instance> &instances = p_scene.get_instances();
	if (instances.is_empty()) {
		// Nothing to draw, and the pyramid misses this frame. A test still gets Forward+'s depth, to compare with
		// Track B's.
		if (render_buffers->has_custom_data(RB_PRISM_TRACK_B)) {
			_get_buffers(render_buffers)->hi_z_valid = false;
		}
		if (!p_dump_dir.is_empty()) {
			_dump(*_get_buffers(render_buffers).ptr(), depth, 0, p_dump_dir);
		}
		return;
	}
	const Ref<PrismTrackBRasterBuffers> buffers = _get_buffers(render_buffers);

	// Every meshlet of every instance, as (instance, meshlet) pairs.
	candidates.clear();
	for (uint32_t i = 0; i < instances.size(); i++) {
		for (uint32_t meshlet = 0; meshlet < instances[i].meshlet_count; meshlet++) {
			candidates.push_back(i);
			candidates.push_back(meshlet);
		}
	}
	const uint32_t candidate_count = candidates.size() / 2;
	ERR_FAIL_COND_MSG(candidate_count > MAX_GROUPS * CULL_GROUP_SIZE, "[Prism RP] Track B owns more meshlets than one dispatch can cull, so it draws none.");

	const LocalVector<Material> &materials = p_scene.get_materials().get_materials();
	_ensure(instance_buffer, instances.size() * sizeof(Instance));
	_ensure(material_buffer, materials.size() * sizeof(Material));
	_ensure(candidate_buffer, candidates.size() * sizeof(uint32_t));
	_ensure(false_negative_buffer, candidate_count * VISIBLE_MESHLET_SIZE);
	_ensure(visible_buffer, 2 * candidate_count * VISIBLE_MESHLET_SIZE);
	_ensure(draw_buffer, 2 * candidate_count * DRAW_COMMAND_SIZE);
	rd->buffer_update(instance_buffer.rid, 0, instances.size() * sizeof(Instance), instances.ptr());
	rd->buffer_update(material_buffer.rid, 0, materials.size() * sizeof(Material), materials.ptr());
	rd->buffer_update(candidate_buffer.rid, 0, candidates.size() * sizeof(uint32_t), candidates.ptr());

	const uint32_t hi_z_mips = buffers->hi_z_mips.size();
	// The first phase tests against last frame's pyramid, once there is one.
	_fill_ubo(p_render_data, 0, candidate_count, hi_z_mips, buffers->hi_z_valid);
	_fill_ubo(p_render_data, 1, candidate_count, hi_z_mips, true);
	_reset_lists(false);

	const RendererRD::MeshStorage::TrackBBuffers geometry = RendererRD::MeshStorage::get_singleton()->track_b_get_buffers();
	const RID framebuffer = FramebufferCacheRD::get_singleton()->get_cache(buffers->vis_buffer, depth);

	// The alpha-tested list samples each material's albedo alpha: every slot is bound, the unused ones to white.
	const RendererRD::MaterialStorage::Samplers samplers = render_buffers->get_samplers();
	const RID white = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
	const LocalVector<PrismTrackBMaterials::TextureSlot> &slots = p_scene.get_materials().get_texture_slots();
	RD::Uniform textures;
	textures.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	textures.binding = 9;
	for (uint32_t i = 0; i < PrismTrackBMaterials::TEXTURE_SLOTS; i++) {
		if (i < slots.size()) {
			// BaseMaterial3D's filters are RSE's, one place further on (RSE's first is "default").
			const RSE::CanvasItemTextureFilter filter = RSE::CanvasItemTextureFilter(slots[i].filter + 1);
			textures.append_id(samplers.get_sampler(filter, slots[i].repeat ? RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED : RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED));
			textures.append_id(slots[i].texture);
		} else {
			textures.append_id(nearest_sampler());
			textures.append_id(white);
		}
	}
	const RD::Uniform raster_uniforms[] = {
		RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, cull_ubos[0]),
		buffer_uniform(1, geometry.meshlets),
		buffer_uniform(2, instance_buffer.rid),
		buffer_uniform(3, geometry.positions),
		buffer_uniform(4, geometry.meshlet_vertices),
		buffer_uniform(5, geometry.meshlet_triangles),
		buffer_uniform(6, visible_buffer.rid),
	};
	UniformSetCacheRD *set_cache = UniformSetCacheRD::get_singleton();
	const RID opaque_set = set_cache->get_cache(raster_shaders[0], 0, raster_uniforms[0], raster_uniforms[1], raster_uniforms[2], raster_uniforms[3],
			raster_uniforms[4], raster_uniforms[5], raster_uniforms[6]);
	const RID masked_set = set_cache->get_cache(raster_shaders[1], 0, raster_uniforms[0], raster_uniforms[1], raster_uniforms[2], raster_uniforms[3],
			raster_uniforms[4], raster_uniforms[5], raster_uniforms[6], buffer_uniform(7, geometry.attributes), buffer_uniform(8, material_buffer.rid), textures);

	// Phase 1 draws what last frame's depth doesn't hide and queues the rest. Phase 2 tests those against this frame's
	// depth, which now holds phase 1's meshlets too.
	for (uint32_t phase = 0; phase < 2; phase++) {
		begin_pass("meshlet_cull", phase);
		_cull(phase, buffers->hi_z, candidate_count, geometry);
		end_pass();
		begin_pass("visbuf_raster", phase);
		_draw(framebuffer, phase == 0, opaque_set, masked_set);
		end_pass();
		if (!p_dump_dir.is_empty()) {
			_read_back(counter_buffer, p_dump_dir.path_join(vformat("phase%d_counters.bin", phase + 1)));
			rd->buffer_get_data_async(counter_buffer, callable_mp_static(&append_counters).bind(p_dump_dir.path_join("counters.log"), phase + 1));
			_read_back(visible_buffer.rid, p_dump_dir.path_join(vformat("phase%d_visible.bin", phase + 1)));
		}
		begin_pass("visbuf_hi_z", phase);
		_build_hi_z(depth, *buffers.ptr());
		end_pass();
		if (phase == 0) {
			_reset_lists(true);
		}
	}
	buffers->hi_z_valid = true;

	if (!p_dump_dir.is_empty()) {
		rd->texture_get_data_async(buffers->vis_buffer, 0, callable_mp_static(&write_file).bind(p_dump_dir.path_join("vis.bin")));
		_dump(*buffers.ptr(), depth, candidate_count, p_dump_dir);
	}
}

// Forward+'s depth can't be copied from, so the Hi-Z shader's first pass copies it into a texture that can.
void PrismTrackBRaster::_dump(PrismTrackBRasterBuffers &p_buffers, RID p_depth, uint32_t p_candidates, const String &p_dump_dir) {
	RD *rd = RD::get_singleton();
	if (p_buffers.depth_copy.is_null()) {
		RD::TextureFormat format;
		format.format = RD::DATA_FORMAT_R32_SFLOAT;
		format.width = p_buffers.size.x;
		format.height = p_buffers.size.y;
		format.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
		p_buffers.depth_copy = rd->texture_create(format, RD::TextureView());
	}
	const RID set = UniformSetCacheRD::get_singleton()->get_cache(hi_z_shader, 0, sampled_uniform(0, p_depth),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 1, p_buffers.depth_copy));
	const HiZPushConstants push_constants = { { p_buffers.size.x, p_buffers.size.y }, { p_buffers.size.x, p_buffers.size.y }, 0, 0 };
	const RD::ComputeListID list = rd->compute_list_begin();
	rd->compute_list_bind_compute_pipeline(list, hi_z_pipeline);
	rd->compute_list_bind_uniform_set(list, set, 0);
	rd->compute_list_set_push_constant(list, &push_constants, sizeof(push_constants));
	rd->compute_list_dispatch(list, (p_buffers.size.x + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, (p_buffers.size.y + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, 1);
	rd->compute_list_end();
	rd->texture_get_data_async(p_buffers.depth_copy, 0, callable_mp_static(&write_file).bind(p_dump_dir.path_join("depth.bin")));
	Dictionary raster;
	raster["width"] = p_buffers.size.x;
	raster["height"] = p_buffers.size.y;
	raster["candidates"] = p_candidates;
	write_file(JSON::stringify(raster).to_utf8_buffer(), p_dump_dir.path_join("raster.json"));
}

void PrismTrackBRaster::render_debug_view(RenderDataRD *p_render_data, DebugView p_view) {
	if (!initialized || p_view == DEBUG_VIEW_OFF) {
		return;
	}
	RenderSceneBuffersRD *render_buffers = p_render_data->render_buffers.ptr();
	const Ref<PrismTrackBRasterBuffers> buffers = _get_buffers(render_buffers);
	const RID set = UniformSetCacheRD::get_singleton()->get_cache(debug_shader, 0,
			sampled_uniform(0, buffers->vis_buffer),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 1, render_buffers->get_internal_texture(0)));
	const DebugViewPushConstants push_constants = { { uint32_t(buffers->size.x), uint32_t(buffers->size.y) }, uint32_t(p_view), 0 };

	RD *rd = RD::get_singleton();
	const RD::ComputeListID list = rd->compute_list_begin();
	rd->compute_list_bind_compute_pipeline(list, debug_pipeline);
	rd->compute_list_bind_uniform_set(list, set, 0);
	rd->compute_list_set_push_constant(list, &push_constants, sizeof(push_constants));
	rd->compute_list_dispatch(list, (buffers->size.x + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, (buffers->size.y + IMAGE_GROUP_SIZE - 1) / IMAGE_GROUP_SIZE, 1);
	rd->compute_list_end();
}
