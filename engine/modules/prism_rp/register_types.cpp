#include "register_types.h"

#include "prism_scene_renderer.h"
#include "prism_shaders.gen.h"

#include "core/config/project_settings.h"
#include "core/os/os.h"
#include "core/string/print_string.h"
#include "core/variant/variant.h"
#include "servers/rendering/renderer_rd/renderer_compositor_rd.h"
#include "servers/rendering/rendering_device.h"

#ifdef TOOLS_ENABLED
#include "editor/prism_meshlet_import_plugin.h"
#endif

namespace {

const char *TRACK_B_SETTING = "rendering/prism_rp/track_b";

// The project setting offers Off and Auto. Force is a developer switch, command line only, that every build accepts
// so a release export can be measured with Track B drawing.
enum TrackBMode {
	TRACK_B_OFF,
	TRACK_B_AUTO,
	TRACK_B_FORCE,
};

const char *TRACK_B_MODE_NAMES[] = { "off", "auto", "force" };

// What the GPU offers Track B, taken from the RenderingDevice features the engine patches add.
struct PrismCapabilities {
	bool mesh_shader = false;
	bool task_shader = false;
	bool draw_indirect_count = false;
	bool nonuniform_image_indexing = false;

	// "mesh" needs mesh shaders and GPU-written draw counts. Without mesh shaders, geometry can still be
	// pulled in a vertex shader and drawn with indirect counts.
	String gpu_path() const {
		if (mesh_shader && draw_indirect_count) {
			return "mesh";
		}
		if (draw_indirect_count) {
			return "vertex-pulling";
		}
		return "unavailable";
	}

	// Track B draws only on the mesh path, and its materials index a texture array per pixel.
	bool runs_track_b() const {
		return gpu_path() == "mesh" && nonuniform_image_indexing;
	}
};

PrismCapabilities query_capabilities(RenderingDevice *p_device) {
	PrismCapabilities capabilities;
	capabilities.mesh_shader = p_device->has_feature(RenderingDevice::SUPPORTS_MESH_SHADER);
	capabilities.task_shader = p_device->has_feature(RenderingDevice::SUPPORTS_TASK_SHADER);
	capabilities.draw_indirect_count = p_device->has_feature(RenderingDevice::SUPPORTS_DRAW_INDIRECT_COUNT);
	capabilities.nonuniform_image_indexing = p_device->has_feature(RenderingDevice::SUPPORTS_NONUNIFORM_SAMPLED_IMAGE_INDEXING);
	return capabilities;
}

// Runs when the compositor creates the Forward+ scene renderer. Off, or a GPU Track B can't run on, keeps the stock
// renderer (nullptr). Auto installs Prism's renderer with Track B dormant; force installs it with Track B active.
RendererSceneRenderRD *scene_renderer_factory() {
	// The setting can't select force: any value but Auto means off.
	TrackBMode mode = int(GLOBAL_GET(TRACK_B_SETTING)) == TRACK_B_AUTO ? TRACK_B_AUTO : TRACK_B_OFF;
	String source = "setting";
	// Debug modes, mostly for tests: see PrismSceneRenderer::Options.
	PrismSceneRenderer::Options options;
	for (const String &argument : OS::get_singleton()->get_cmdline_user_args()) {
		if (argument.begins_with("--prism-trackb-dump=")) {
			options.dump_dir = argument.trim_prefix("--prism-trackb-dump=");
		} else if (argument == "--prism-trackb-own=none") {
			options.own_nothing = true;
		} else if (argument == "--prism-trackb-lod=off") {
			options.lod = false;
		} else if (argument.begins_with("--prism-trackb-lod=")) {
			WARN_PRINT("[Prism RP] Ignoring " + argument + ", expected --prism-trackb-lod=off.");
		} else if (argument == "--prism-trackb-view=instances") {
			options.debug_view = PrismTrackBRaster::DEBUG_VIEW_INSTANCES;
		} else if (argument == "--prism-trackb-view=meshlets") {
			options.debug_view = PrismTrackBRaster::DEBUG_VIEW_MESHLETS;
		} else if (argument == "--prism-trackb-view=lod") {
			options.debug_view = PrismTrackBRaster::DEBUG_VIEW_LOD;
		} else if (argument.begins_with("--prism-trackb-view=") || argument.begins_with("--prism-trackb-own=")) {
			WARN_PRINT("[Prism RP] Ignoring " + argument + ", expected --prism-trackb-view=instances, meshlets or lod, or --prism-trackb-own=none.");
		} else if (argument == "--prism-trackb=off") {
			mode = TRACK_B_OFF;
			source = "command line";
		} else if (argument == "--prism-trackb=auto") {
			mode = TRACK_B_AUTO;
			source = "command line";
		} else if (argument == "--prism-trackb=force") {
			mode = TRACK_B_FORCE;
			source = "command line";
		} else if (argument.begins_with("--prism-trackb=")) {
			WARN_PRINT("[Prism RP] Ignoring " + argument + ", expected --prism-trackb=off, auto or force.");
		}
	}

	const PrismCapabilities capabilities = query_capabilities(RenderingDevice::get_singleton());
	const bool install = mode != TRACK_B_OFF && capabilities.runs_track_b();
	String renderer = "stock";
	if (install) {
		renderer = mode == TRACK_B_FORCE ? "Prism, Track B active" : "Prism, Track B dormant";
	} else if (mode != TRACK_B_OFF) {
		renderer = "stock, this GPU can't run Track B";
	}
	print_line(vformat("[Prism RP] Track B: %s (%s) | GPU path: %s | renderer: %s", TRACK_B_MODE_NAMES[mode], source, capabilities.gpu_path(), renderer));

	options.track_b_enabled = mode == TRACK_B_FORCE;
	return install ? memnew(PrismSceneRenderer(options)) : nullptr;
}

#ifdef TOOLS_ENABLED
Ref<PrismMeshletImportPlugin> meshlet_import_plugin;
#endif

} // namespace

// SERVERS runs before the display server and the rendering server are created, so the setting exists by the time the
// compositor asks for a scene renderer, and the factory is in place before it does. The RenderingDevice is only needed
// when the factory runs, which is after it exists.
void initialize_prism_rp_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SERVERS) {
		GLOBAL_DEF(PropertyInfo(Variant::INT, TRACK_B_SETTING, PROPERTY_HINT_ENUM, "Off,Auto"), TRACK_B_OFF);
		RendererCompositorRD::scene_renderer_factory = scene_renderer_factory;
	} else if (p_level == MODULE_INITIALIZATION_LEVEL_SCENE) {
		print_line("[Prism RP] engine module loaded");
		print_verbose(vformat("[Prism RP] %d Track B shaders embedded", int(sizeof(PRISM_EMBEDDED_SHADERS) / sizeof(PRISM_EMBEDDED_SHADERS[0]))));
#ifdef TOOLS_ENABLED
	} else if (p_level == MODULE_INITIALIZATION_LEVEL_EDITOR) {
		meshlet_import_plugin.instantiate();
		ResourceImporterScene::add_post_importer_plugin(meshlet_import_plugin);
#endif
	}
}

void uninitialize_prism_rp_module(ModuleInitializationLevel p_level) {
	if (p_level == MODULE_INITIALIZATION_LEVEL_SERVERS) {
		RendererCompositorRD::scene_renderer_factory = nullptr;
#ifdef TOOLS_ENABLED
	} else if (p_level == MODULE_INITIALIZATION_LEVEL_EDITOR) {
		ResourceImporterScene::remove_post_importer_plugin(meshlet_import_plugin);
		meshlet_import_plugin.unref();
#endif
	}
}
