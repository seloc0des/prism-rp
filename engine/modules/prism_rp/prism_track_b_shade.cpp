#include "prism_track_b_shade.h"

#include "core/object/callable_mp.h"
#include "servers/rendering/renderer_rd/environment/fog.h"
#include "servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h"
#include "servers/rendering/renderer_rd/renderer_scene_render_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_globals.h"
#include "servers/rendering/storage/camera_attributes_storage.h"

using namespace PrismTrackBRD;

namespace {

constexpr uint32_t TILE_SIZE = 8; // PRISM_VIS_TILE_SIZE, and every pass's workgroup is 8x8.
constexpr uint32_t BINS = 256; // PRISM_MAX_TILE_MATERIALS: higher material IDs share the last bin.
constexpr uint32_t SHADE_DISPATCH_WIDTH = 256; // PRISM_SHADE_DISPATCH_WIDTH
constexpr uint32_t WORK_ITEM_SIZE = 8;
constexpr uint32_t DISPATCH_SIZE = 16;
constexpr uint32_t COUNTERS_SIZE = 16;

// The dump's readbacks: what each one holds, in the order shade() requests them.
const char *DUMP_NAMES[3] = { "color", "normal_roughness", "velocity" };

void store_vec4(float *r_value, float p_x, float p_y, float p_z, float p_w) {
	r_value[0] = p_x;
	r_value[1] = p_y;
	r_value[2] = p_z;
	r_value[3] = p_w;
}

RID linear_sampler() {
	return RendererRD::MaterialStorage::get_singleton()->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
}

RID normal_roughness_texture(RenderSceneBuffersRD *p_render_buffers) {
	return p_render_buffers->has_texture(RB_SCOPE_FORWARD_CLUSTERED, RB_TEX_NORMAL_ROUGHNESS) ? p_render_buffers->get_texture(RB_SCOPE_FORWARD_CLUSTERED, RB_TEX_NORMAL_ROUGHNESS) : RID();
}

} // namespace

PrismTrackBShade::~PrismTrackBShade() {
	RD *rd = RD::get_singleton();
	free_buffer(work_items);
	for (const RID &texture : dump_textures) {
		if (texture.is_valid()) {
			rd->free_rid(texture);
		}
	}
	// Freeing a shader frees its pipelines.
	for (const RID &rid : { dispatch_buffer, indirect_buffer, counter_buffer, ubos[0], ubos[1], no_velocity, classify_shader, resolve_shader, shade_shader, dump_shader }) {
		if (rid.is_valid()) {
			rd->free_rid(rid);
		}
	}
}

bool PrismTrackBShade::initialize() {
	if (initialized || failed) {
		return initialized;
	}
	RD *rd = RD::get_singleton();
	classify_shader = compile("Prism Track B classify", { { RD::SHADER_STAGE_COMPUTE, "vis_tile_classify.comp.glsl" } });
	resolve_shader = compile("Prism Track B resolve", { { RD::SHADER_STAGE_COMPUTE, "vis_resolve_normal_roughness.comp.glsl" } });
	shade_shader = compile("Prism Track B shade", { { RD::SHADER_STAGE_COMPUTE, "vis_shade_materials.comp.glsl" } });
	dump_shader = compile("Prism Track B dump copy", { { RD::SHADER_STAGE_COMPUTE, "vis_dump_copy.comp.glsl" } });
	if (classify_shader.is_null() || resolve_shader.is_null() || shade_shader.is_null() || dump_shader.is_null()) {
		failed = true;
		return false;
	}

	classify_pipeline = rd->compute_pipeline_create(classify_shader);
	resolve_pipeline = rd->compute_pipeline_create(resolve_shader);
	shade_pipeline = rd->compute_pipeline_create(shade_shader);
	dump_pipeline = rd->compute_pipeline_create(dump_shader);
	dispatch_buffer = rd->storage_buffer_create(DISPATCH_SIZE);
	indirect_buffer = rd->storage_buffer_create(DISPATCH_SIZE, {}, RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
	counter_buffer = rd->storage_buffer_create(COUNTERS_SIZE);
	for (RID &rid : ubos) {
		rid = rd->uniform_buffer_create(sizeof(VisibilityShadeUBO));
	}

	RD::TextureFormat format;
	format.format = RD::DATA_FORMAT_R16G16_SFLOAT;
	format.width = 1;
	format.height = 1;
	format.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT;
	no_velocity = rd->texture_create(format, RD::TextureView());
	initialized = true;
	return true;
}

// The camera Forward+ draws the main view with, and what bounds the work items.
void PrismTrackBShade::_fill_ubo(const RenderDataRD *p_render_data, uint32_t p_max_work_items, bool p_count) {
	const RenderSceneDataRD *scene = p_render_data->scene_data;
	const Size2i size = p_render_data->render_buffers->get_internal_size();
	ubo = {};

	Projection view_proj;
	Projection prev_view_proj;
	view_projections(scene, view_proj, prev_view_proj);
	RendererRD::MaterialStorage::store_camera(view_proj, ubo.view_proj);
	RendererRD::MaterialStorage::store_camera(prev_view_proj, ubo.prev_view_proj);
	RendererRD::MaterialStorage::store_camera(Projection(scene->cam_transform.affine_inverse()), ubo.view);
	const Vector3 camera = scene->cam_transform.origin;
	store_vec4(ubo.camera_pos, camera.x, camera.y, camera.z, 1.0f);
	store_vec4(ubo.taa_jitter, scene->taa_jitter.x, scene->taa_jitter.y, scene->prev_taa_jitter.x, scene->prev_taa_jitter.y);

	ubo.viewport_and_limits[0] = size.x;
	ubo.viewport_and_limits[1] = size.y;
	ubo.viewport_and_limits[2] = Math::division_round_up(uint32_t(size.x), TILE_SIZE);
	ubo.viewport_and_limits[3] = p_max_work_items;
	ubo.flags[0] = (scene->cam_orthogonal ? FLAG_ORTHOGONAL : 0) | (p_count ? FLAG_COUNT : 0);
}

// What Forward+ lights and fogs its opaque pass with, as RenderSceneDataRD::update_ubo and LightStorage pack it.
void PrismTrackBShade::_fill_lighting(const RenderDataRD *p_render_data) {
	RendererSceneRenderRD *scene_render = RendererSceneRenderRD::get_singleton();
	const RenderSceneDataRD *scene = p_render_data->scene_data;
	uint32_t &flags = ubo.flags[0];
	flags &= FLAG_ORTHOGONAL | FLAG_COUNT;
	store_vec4(ubo.sun_dir_and_energy, 0, 0, 0, 0);
	store_vec4(ubo.sun_color_and_specular, 0, 0, 0, 0);
	store_vec4(ubo.ambient_and_emission, 0, 0, 0, 1);
	store_vec4(ubo.fog_color_and_density, 0, 0, 0, 0);
	store_vec4(ubo.fog_height_and_depth, 0, 0, 0, 0);
	store_vec4(ubo.fog_params, 0, 0, 1, 1);

	flags |= scene->calculate_motion_vectors && p_render_data->render_buffers->has_velocity_buffer(false) ? FLAG_MOTION_VECTORS : 0;
	// Forward+ writes an opaque surface's alpha as one, or as its subsurface strength (zero here) when specular goes to
	// its own buffer. Track B can't tell which this frame does, so it writes zero, which keeps subsurface scattering off
	// its pixels, except over a transparent background, which turns subsurface scattering off and needs the one.
	flags |= p_render_data->transparent_bg ? FLAG_OPAQUE_ALPHA : 0;

	// The first directional light that lights the scene, as Forward+'s first directional light.
	RendererRD::LightStorage *light_storage = RendererRD::LightStorage::get_singleton();
	for (uint32_t i = 0; p_render_data->lights && i < p_render_data->lights->size(); i++) {
		const RID instance = (*p_render_data->lights)[i];
		const RID light = light_storage->light_instance_get_base_light(instance);
		if (light_storage->light_get_type(light) != RSE::LIGHT_DIRECTIONAL || light_storage->light_directional_get_sky_mode(light) == RSE::LIGHT_DIRECTIONAL_SKY_MODE_SKY_ONLY) {
			continue;
		}
		const Vector3 direction = light_storage->light_instance_get_base_transform(instance).basis.xform(Vector3(0, 0, 1)).normalized();
		float energy = (light_storage->light_is_negative(light) ? -1.0f : 1.0f) * light_storage->light_get_param(light, RSE::LIGHT_PARAM_ENERGY);
		energy *= scene_render->is_using_physical_light_units() ? light_storage->light_get_param(light, RSE::LIGHT_PARAM_INTENSITY) : Math::PI;
		if (p_render_data->camera_attributes.is_valid()) {
			energy *= RSG::camera_attributes->camera_attributes_get_exposure_normalization_factor(p_render_data->camera_attributes);
		}
		const Color color = light_storage->light_get_color(light).srgb_to_linear();
		store_vec4(ubo.sun_dir_and_energy, direction.x, direction.y, direction.z, energy);
		store_vec4(ubo.sun_color_and_specular, color.r, color.g, color.b, light_storage->light_get_param(light, RSE::LIGHT_PARAM_SPECULAR));
		flags |= FLAG_SUN;
		break;
	}
	if (p_render_data->camera_attributes.is_valid()) {
		ubo.ambient_and_emission[3] = RSG::camera_attributes->camera_attributes_get_exposure_normalization_factor(p_render_data->camera_attributes);
	}

	// Without an environment, Forward+'s ambient is the clear colour.
	const RID environment = p_render_data->environment;
	if (environment.is_null()) {
		const Color clear = RSG::texture_storage->get_default_clear_color().srgb_to_linear();
		store_vec4(ubo.ambient_and_emission, clear.r, clear.g, clear.b, ubo.ambient_and_emission[3]);
		return;
	}

	// Flat ambient: the colour Forward+ uses when it doesn't read the sky, and the share of it the sky leaves when it
	// does. Gate 4's lighting reads the sky.
	const RSE::EnvironmentBG background = scene_render->environment_get_background(environment);
	const RSE::EnvironmentAmbientSource ambient_source = scene_render->environment_get_ambient_source(environment);
	Color ambient;
	if (ambient_source == RSE::ENV_AMBIENT_SOURCE_BG && (background == RSE::ENV_BG_CLEAR_COLOR || background == RSE::ENV_BG_COLOR)) {
		const Color color = background == RSE::ENV_BG_CLEAR_COLOR ? RSG::texture_storage->get_default_clear_color() : scene_render->environment_get_bg_color(environment);
		ambient = color.srgb_to_linear() * scene_render->environment_get_bg_energy_multiplier(environment);
	} else {
		const bool sky = (ambient_source == RSE::ENV_AMBIENT_SOURCE_BG && background == RSE::ENV_BG_SKY) || ambient_source == RSE::ENV_AMBIENT_SOURCE_SKY;
		if (sky || ambient_source == RSE::ENV_AMBIENT_SOURCE_COLOR) {
			const float share = sky ? 1.0f - scene_render->environment_get_ambient_sky_contribution(environment) : 1.0f;
			ambient = scene_render->environment_get_ambient_light(environment).srgb_to_linear() * (scene_render->environment_get_ambient_light_energy(environment) * share);
		}
	}
	store_vec4(ubo.ambient_and_emission, ambient.r, ambient.g, ambient.b, ubo.ambient_and_emission[3]);

	if (scene_render->environment_get_fog_enabled(environment)) {
		flags |= FLAG_FOG;
		flags |= scene_render->environment_get_fog_mode(environment) == RSE::ENV_FOG_MODE_DEPTH ? FLAG_DEPTH_FOG : 0;
		const Color fog_color = scene_render->environment_get_fog_light_color(environment).srgb_to_linear() * scene_render->environment_get_fog_light_energy(environment);
		store_vec4(ubo.fog_color_and_density, fog_color.r, fog_color.g, fog_color.b, scene_render->environment_get_fog_density(environment));
		const float depth_end = scene_render->environment_get_fog_depth_end(environment) > 0.0f ? scene_render->environment_get_fog_depth_end(environment) : scene->z_far;
		const float depth_begin = MIN(scene_render->environment_get_fog_depth_begin(environment), depth_end - 0.001f);
		store_vec4(ubo.fog_height_and_depth, scene_render->environment_get_fog_height(environment), scene_render->environment_get_fog_height_density(environment), depth_begin, depth_end);
		ubo.fog_params[0] = scene_render->environment_get_fog_depth_curve(environment);
		ubo.fog_params[1] = scene_render->environment_get_fog_sun_scatter(environment);
	}
	flags |= scene_render->fog_use_legacy_blending_get() ? FLAG_FOG_LEGACY_BLENDING : 0;
}

void PrismTrackBShade::_dispatch_on_work_items(RID p_pipeline, RID p_set) {
	RD *rd = RD::get_singleton();
	const RD::ComputeListID list = rd->compute_list_begin();
	rd->compute_list_bind_compute_pipeline(list, p_pipeline);
	rd->compute_list_bind_uniform_set(list, p_set, 0);
	rd->compute_list_dispatch_indirect(list, indirect_buffer, 0);
	rd->compute_list_end();
}

void PrismTrackBShade::resolve(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, const Inputs &p_inputs, RID p_best_fit_normal, bool p_count) {
	if (!initialized) {
		return;
	}
	RD *rd = RD::get_singleton();
	counting = p_count;
	if (counting) {
		rd->buffer_clear(counter_buffer, 0, COUNTERS_SIZE);
	}
	if (p_inputs.vis_buffer.is_null()) {
		return;
	}

	// One work item per material bin in each tile, and a tile's 64 pixels hold at most 64 bins.
	RenderSceneBuffersRD *render_buffers = p_render_data->render_buffers.ptr();
	const Size2i size = render_buffers->get_internal_size();
	const uint32_t tiles_x = Math::division_round_up(uint32_t(size.x), TILE_SIZE);
	const uint32_t tiles_y = Math::division_round_up(uint32_t(size.y), TILE_SIZE);
	const uint32_t bins = MIN(TILE_SIZE * TILE_SIZE, MIN(BINS, p_scene.get_materials().get_materials().size()));
	const uint32_t max_work_items = tiles_x * tiles_y * bins;
	ensure(work_items, max_work_items * WORK_ITEM_SIZE);
	_fill_ubo(p_render_data, max_work_items, p_count);
	rd->buffer_update(ubos[0], 0, sizeof(ubo), &ubo);
	const uint32_t dispatch[4] = { SHADE_DISPATCH_WIDTH, 0, 1, 0 };
	rd->buffer_update(dispatch_buffer, 0, sizeof(dispatch), dispatch);

	begin_pass("vis_classify");
	const RID classify_set = UniformSetCacheRD::get_singleton()->get_cache(classify_shader, 0,
			RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, ubos[0]),
			sampled_uniform(1, p_inputs.vis_buffer),
			buffer_uniform(2, p_inputs.instances),
			buffer_uniform(3, work_items.rid),
			buffer_uniform(4, dispatch_buffer),
			buffer_uniform(5, counter_buffer));
	const RD::ComputeListID list = rd->compute_list_begin();
	rd->compute_list_bind_compute_pipeline(list, classify_pipeline);
	rd->compute_list_bind_uniform_set(list, classify_set, 0);
	rd->compute_list_dispatch(list, tiles_x, tiles_y, 1);
	rd->compute_list_end();
	rd->buffer_copy(dispatch_buffer, indirect_buffer, 0, 0, DISPATCH_SIZE);
	end_pass();

	// Forward+ keeps normal_roughness only while something reads it (SSAO, SSIL, SSR, SDFGI, VoxelGI).
	const RID normal_roughness = normal_roughness_texture(render_buffers);
	if (normal_roughness.is_null()) {
		return;
	}
	begin_pass("vis_resolve");
	const RendererRD::MeshStorage::TrackBBuffers geometry = RendererRD::MeshStorage::get_singleton()->track_b_get_buffers();
	LocalVector<RD::Uniform> uniforms = {
		RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, ubos[0]),
		sampled_uniform(1, p_inputs.vis_buffer),
		buffer_uniform(2, geometry.meshlets),
		buffer_uniform(3, p_inputs.instances),
		buffer_uniform(4, geometry.positions),
		buffer_uniform(5, geometry.attributes),
		buffer_uniform(6, geometry.meshlet_vertices),
		buffer_uniform(7, geometry.meshlet_triangles),
		buffer_uniform(8, p_inputs.materials),
		material_textures(9, p_scene.get_materials(), render_buffers->get_samplers()),
		buffer_uniform(10, work_items.rid),
		buffer_uniform(11, dispatch_buffer),
		RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 12, normal_roughness),
		sampled_uniform(13, p_best_fit_normal),
		buffer_uniform(14, counter_buffer),
	};
	_dispatch_on_work_items(resolve_pipeline, UniformSetCacheRD::get_singleton()->get_cache_vec(resolve_shader, 0, uniforms));
	end_pass();
}

void PrismTrackBShade::shade(RenderDataRD *p_render_data, const PrismTrackBScene &p_scene, const Inputs &p_inputs, const String &p_dump_dir) {
	if (!initialized) {
		return;
	}
	RD *rd = RD::get_singleton();
	RenderSceneBuffersRD *render_buffers = p_render_data->render_buffers.ptr();
	if (p_inputs.vis_buffer.is_valid()) {
		_fill_lighting(p_render_data);
		// Forward+'s froxels, which its pre-opaque work has just filled for this frame.
		RID volumetric_fog = RendererRD::TextureStorage::get_singleton()->texture_rd_get_default(RendererRD::TextureStorage::DEFAULT_RD_TEXTURE_3D_WHITE);
		if (render_buffers->has_custom_data(RB_SCOPE_FOG)) {
			const Ref<RendererRD::Fog::VolumetricFog> fog = render_buffers->get_custom_data(RB_SCOPE_FOG);
			volumetric_fog = fog->fog_map;
			ubo.flags[0] |= FLAG_VOLUMETRIC_FOG;
			ubo.fog_params[2] = fog->length > 0.0f ? 1.0f / fog->length : 1.0f;
			ubo.fog_params[3] = fog->spread > 0.0f ? 1.0f / fog->spread : 1.0f;
		}
		rd->buffer_update(ubos[1], 0, sizeof(ubo), &ubo);

		begin_pass("vis_shade");
		const RendererRD::MeshStorage::TrackBBuffers geometry = RendererRD::MeshStorage::get_singleton()->track_b_get_buffers();
		const RID velocity = (ubo.flags[0] & FLAG_MOTION_VECTORS) ? render_buffers->get_velocity_buffer(false) : no_velocity;
		LocalVector<RD::Uniform> uniforms = {
			RD::Uniform(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, ubos[1]),
			sampled_uniform(1, p_inputs.vis_buffer),
			buffer_uniform(2, geometry.meshlets),
			buffer_uniform(3, p_inputs.instances),
			buffer_uniform(4, geometry.positions),
			buffer_uniform(5, geometry.attributes),
			buffer_uniform(6, geometry.meshlet_vertices),
			buffer_uniform(7, geometry.meshlet_triangles),
			buffer_uniform(8, p_inputs.materials),
			material_textures(9, p_scene.get_materials(), render_buffers->get_samplers()),
			buffer_uniform(10, work_items.rid),
			buffer_uniform(11, dispatch_buffer),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 12, render_buffers->get_internal_texture()),
			RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 13, velocity),
			buffer_uniform(14, counter_buffer),
			RD::Uniform(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 15, Vector<RID>({ linear_sampler(), volumetric_fog })),
		};
		_dispatch_on_work_items(shade_pipeline, UniformSetCacheRD::get_singleton()->get_cache_vec(shade_shader, 0, uniforms));
		end_pass();
	}

	if (!p_dump_dir.is_empty()) {
		_dump(p_render_data, p_dump_dir);
	}
}

void PrismTrackBShade::_dump(RenderDataRD *p_render_data, const String &p_dump_dir) {
	RD *rd = RD::get_singleton();
	RenderSceneBuffersRD *render_buffers = p_render_data->render_buffers.ptr();
	const Size2i size = render_buffers->get_internal_size();
	if (size != dump_size) {
		for (RID &texture : dump_textures) {
			if (texture.is_valid()) {
				rd->free_rid(texture);
			}
			RD::TextureFormat format;
			format.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
			format.width = size.x;
			format.height = size.y;
			format.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
			texture = rd->texture_create(format, RD::TextureView());
		}
		dump_size = size;
	}

	const uint64_t frame = RSG::rasterizer->get_frame_number();
	const RID sources[3] = {
		render_buffers->get_internal_texture(),
		normal_roughness_texture(render_buffers),
		render_buffers->has_velocity_buffer(false) ? render_buffers->get_velocity_buffer(false) : RID(),
	};
	for (uint32_t i = 0; i < 3; i++) {
		if (sources[i].is_null()) {
			continue;
		}
		const RID set = UniformSetCacheRD::get_singleton()->get_cache(dump_shader, 0, sampled_uniform(0, sources[i]),
				RD::Uniform(RD::UNIFORM_TYPE_IMAGE, 1, dump_textures[i]));
		const RD::ComputeListID list = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(list, dump_pipeline);
		rd->compute_list_bind_uniform_set(list, set, 0);
		rd->compute_list_dispatch(list, Math::division_round_up(uint32_t(size.x), TILE_SIZE), Math::division_round_up(uint32_t(size.y), TILE_SIZE), 1);
		rd->compute_list_end();
		rd->texture_get_data_async(dump_textures[i], 0, callable_mp_static(&write_readback).bind(p_dump_dir, DUMP_NAMES[i], frame));
	}
	if (counting) {
		rd->buffer_get_data_async(counter_buffer, callable_mp_static(&write_readback).bind(p_dump_dir, "shade_counters", frame));
	}
}
