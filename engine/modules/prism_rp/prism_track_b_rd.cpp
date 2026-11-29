#include "prism_track_b_rd.h"

#include "prism_shaders.gen.h"

#include "core/io/file_access.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"

namespace {

struct StageOrder {
	bool operator()(const RD::ShaderStageSPIRVData &p_a, const RD::ShaderStageSPIRVData &p_b) const {
		return p_a.shader_stage < p_b.shader_stage;
	}
};

} // namespace

namespace PrismTrackBRD {

RID compile(const char *p_name, const LocalVector<Pair<RD::ShaderStage, const char *>> &p_stages) {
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

void ensure(Buffer &r_buffer, uint32_t p_size, BitField<RD::StorageBufferUsage> p_usage) {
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

void free_buffer(Buffer &r_buffer) {
	if (r_buffer.rid.is_valid()) {
		RD::get_singleton()->free_rid(r_buffer.rid);
	}
	r_buffer = Buffer();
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

RD::Uniform material_textures(int p_binding, const PrismTrackBMaterials &p_materials, const RendererRD::MaterialStorage::Samplers &p_samplers) {
	const RID white = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
	const LocalVector<PrismTrackBMaterials::TextureSlot> &slots = p_materials.get_texture_slots();
	RD::Uniform textures;
	textures.uniform_type = RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE;
	textures.binding = p_binding;
	for (uint32_t i = 0; i < PrismTrackBMaterials::TEXTURE_SLOTS; i++) {
		if (i < slots.size()) {
			// BaseMaterial3D's filters are RSE's, one place further on (RSE's first is "default").
			const RSE::CanvasItemTextureFilter filter = RSE::CanvasItemTextureFilter(slots[i].filter + 1);
			textures.append_id(p_samplers.get_sampler(filter, slots[i].repeat ? RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED : RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED));
			textures.append_id(slots[i].texture);
		} else {
			textures.append_id(nearest_sampler());
			textures.append_id(white);
		}
	}
	return textures;
}

void view_projections(const RenderSceneDataRD *p_scene, Projection &r_view_proj, Projection &r_prev_view_proj) {
	r_view_proj = p_scene->get_cam_projection() * Projection(p_scene->cam_transform.affine_inverse());
	Projection prev_correction;
	prev_correction.set_depth_correction(true);
	prev_correction.add_jitter_offset(p_scene->prev_taa_jitter);
	r_prev_view_proj = prev_correction * p_scene->prev_cam_projection * Projection(p_scene->prev_cam_transform.affine_inverse());
}

void write_file(const Vector<uint8_t> &p_data, const String &p_path) {
	Ref<FileAccess> file = FileAccess::open(p_path, FileAccess::WRITE);
	ERR_FAIL_COND_MSG(file.is_null(), vformat("[Prism RP] Can't write %s.", p_path));
	file->store_buffer(p_data);
}

void write_readback(const Vector<uint8_t> &p_data, const String &p_dir, const String &p_name, uint64_t p_frame) {
	write_file(p_data, p_dir.path_join(p_name + ".bin"));
	const String log_path = p_dir.path_join("readbacks.log");
	Ref<FileAccess> log = FileAccess::open(log_path, FileAccess::READ_WRITE);
	if (log.is_null()) {
		log = FileAccess::open(log_path, FileAccess::WRITE);
	}
	ERR_FAIL_COND_MSG(log.is_null(), vformat("[Prism RP] Can't write %s.", log_path));
	log->seek_end();
	log->store_string(vformat("%s %d\n", p_name, p_frame));
}

void begin_pass(const String &p_name) {
	RD::get_singleton()->capture_timestamp("prism_begin:" + p_name);
}

void end_pass() {
	RD::get_singleton()->capture_timestamp("prism_end:");
}

} // namespace PrismTrackBRD
