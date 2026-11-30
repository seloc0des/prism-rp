#pragma once

#include "prism_track_b_materials.h"

#include "core/math/transform_3d.h"
#include "core/string/ustring.h"

// The surfaces Track B draws in one render, packed as its shaders read them: a GpuInstance per surface and the
// material table they index. PrismSceneRenderer decides which surfaces to offer; this keeps the ones whose meshlets
// are on the GPU and whose material Track B can draw.
class PrismTrackBScene {
public:
	// The layout and flags in addons/prism_rp/shaders/include/visibility_common.glsl.
	struct GpuInstance {
		float world_from_local[16]; // Column-major.
		float prev_world_from_local[16];
		uint32_t meshlet_offset;
		uint32_t meshlet_count;
		uint32_t vertex_base;
		uint32_t material_id;
		uint32_t flags;
		uint32_t pad[3];
	};
	static_assert(sizeof(GpuInstance) == 160);

	static constexpr uint32_t INSTANCE_FLAG_VISIBLE = 1 << 0;
	static constexpr uint32_t INSTANCE_FLAG_TWO_SIDED = 1 << 1;
	static constexpr uint32_t INSTANCE_FLAG_ALPHA_TEST = 1 << 2;
	static constexpr uint32_t INSTANCE_FLAG_DYNAMIC = 1 << 4;

	void clear();
	// p_mesh_surface is what MeshStorage::mesh_get_surface() returns. p_dynamic is Forward+'s INSTANCE_DATA_FLAGS_DYNAMIC
	// for the instance, which its normal_roughness encoding carries. False leaves the surface to Forward+.
	bool add_surface(RID p_mesh, uint32_t p_surface_index, void *p_mesh_surface, RID p_material, const Transform3D &p_transform, const Transform3D &p_prev_transform,
			bool p_dynamic);

	const LocalVector<GpuInstance> &get_instances() const { return instances; }
	const PrismTrackBMaterials &get_materials() const { return materials; }

	// The packed buffers as JSON, for tests: each instance with the mesh, surface and material it came from.
	String to_json() const;

private:
	struct Source {
		RID mesh;
		uint32_t surface_index = 0;
		RID material;
	};

	LocalVector<GpuInstance> instances;
	LocalVector<Source> sources; // Parallel to instances.
	PrismTrackBMaterials materials;
};
