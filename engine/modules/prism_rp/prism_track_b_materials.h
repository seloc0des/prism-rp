#pragma once

#include "core/templates/hash_map.h"
#include "core/templates/local_vector.h"
#include "core/templates/rid.h"

// Track B's material table for one render: a GpuPbrMaterial for every material it draws, and the textures they
// sample, which share one array of TEXTURE_SLOTS. Only a BaseMaterial3D whose shader and values GpuPbrMaterial can
// hold gets an entry (engine patch 0012 publishes what its shader does); everything else stays on Forward+.
class PrismTrackBMaterials {
public:
	// The layouts and flags in addons/prism_rp/shaders/include/vis_shading_common.glsl.
	struct GpuPbrMaterial {
		float base_color_factor[4]; // Linear Rec.709.
		float emissive_and_roughness[4];
		float metallic_ao_alpha[4]; // Metallic, AO strength, alpha cutoff, normal scale.
		uint32_t tex_indices[4]; // Albedo, normal, ORM, emissive.
		uint32_t flags;
		uint32_t pad[3];
	};
	static_assert(sizeof(GpuPbrMaterial) == 80);

	static constexpr uint32_t FLAG_DOUBLE_SIDED = 1 << 0;
	static constexpr uint32_t FLAG_ALPHA_TEST = 1 << 1;
	static constexpr uint32_t FLAG_UNSHADED = 1 << 2;
	static constexpr uint32_t FLAG_USE_ORM_PACKED = 1 << 3;
	static constexpr uint32_t TEXTURE_SLOTS = 256;
	static constexpr uint32_t INVALID_TEXTURE = 0xFFFFFFFF;

	// A texture as the shaders sample it: an RD texture (an sRGB view for colour) with a material's filter and
	// repeat. Two materials sampling one texture the same way share its slot.
	struct TextureSlot {
		RID texture;
		uint32_t filter = 0; // A BaseMaterial3D::TextureFilter.
		bool repeat = false;

		bool operator==(const TextureSlot &p_other) const {
			return texture == p_other.texture && filter == p_other.filter && repeat == p_other.repeat;
		}
		static uint32_t hash(const TextureSlot &p_slot);
	};

	static constexpr int32_t REJECTED = -1;

	void clear();
	// The index of p_material's GpuPbrMaterial, or REJECTED if Track B can't draw it, including when its textures
	// don't fit in the slots left.
	int32_t get_index(RID p_material);

	const LocalVector<GpuPbrMaterial> &get_materials() const { return materials; }
	const LocalVector<TextureSlot> &get_texture_slots() const { return texture_slots; }

private:
	struct TextureRequest {
		TextureSlot slot;
		uint32_t *index = nullptr; // Where the slot's index goes.
	};
	using TextureRequests = LocalVector<TextureRequest>;

	HashMap<RID, int32_t> indices;
	LocalVector<GpuPbrMaterial> materials;
	LocalVector<TextureSlot> texture_slots;
	HashMap<TextureSlot, uint32_t, TextureSlot> slot_indices;

	bool _pack(RID p_material, GpuPbrMaterial &r_material, TextureRequests &r_textures) const;
	bool _assign_slots(TextureRequests &p_textures);
};
