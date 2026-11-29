#include "prism_track_b_materials.h"

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "core/math/vector4.h"
#include "core/templates/hashfuncs.h"
#include "scene/resources/material.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/rendering_server_types.h"

namespace {

using Features = RenderingServerTypes::TrackBMaterialFeatures;

// BaseMaterial3D sets every parameter its shader declares, so a missing one or one of another type means the material
// isn't what its features say, and Track B leaves it alone.
template <typename T>
bool get_param(RID p_material, const StringName &p_name, Variant::Type p_type, T &r_value) {
	const Variant value = RendererRD::MaterialStorage::get_singleton()->material_get_param(p_material, p_name);
	if (value.get_type() != p_type) {
		return false;
	}
	r_value = value;
	return true;
}

// What BaseMaterial3D stores for a texture channel (see _get_texture_mask in scene/resources/material.cpp).
Vector4 channel_mask(BaseMaterial3D::TextureChannel p_channel) {
	switch (p_channel) {
		case BaseMaterial3D::TEXTURE_CHANNEL_RED:
			return Vector4(1, 0, 0, 0);
		case BaseMaterial3D::TEXTURE_CHANNEL_GREEN:
			return Vector4(0, 1, 0, 0);
		case BaseMaterial3D::TEXTURE_CHANNEL_BLUE:
			return Vector4(0, 0, 1, 0);
		default:
			return Vector4();
	}
}

void store_rgb(const Color &p_color, float p_scale, float *r_value) {
	r_value[0] = p_color.r * p_scale;
	r_value[1] = p_color.g * p_scale;
	r_value[2] = p_color.b * p_scale;
}

} // namespace

uint32_t PrismTrackBMaterials::TextureSlot::hash(const TextureSlot &p_slot) {
	return hash_fmix32(hash_murmur3_one_64(p_slot.texture.get_id(), hash_murmur3_one_32(p_slot.filter | (uint32_t(p_slot.repeat) << 8))));
}

void PrismTrackBMaterials::clear() {
	indices.clear();
	materials.clear();
	texture_slots.clear();
	slot_indices.clear();
}

int32_t PrismTrackBMaterials::get_index(RID p_material) {
	if (const int32_t *index = indices.getptr(p_material)) {
		return *index;
	}

	GpuPbrMaterial material = {};
	TextureRequests textures;
	int32_t index = REJECTED;
	if (_pack(p_material, material, textures) && _assign_slots(textures)) {
		index = int32_t(materials.size());
		materials.push_back(material);
	}
	indices.insert(p_material, index);
	return index;
}

// Mirrors the shader BaseMaterial3D generates for the features Track B allows, so Track B's shading gets the values
// Forward+'s does. Shading them the way Forward+ does is that shader's job.
bool PrismTrackBMaterials::_pack(RID p_material, GpuPbrMaterial &r_material, TextureRequests &r_textures) const {
	int64_t features_value = 0;
	if (!get_param(p_material, SNAME(Features::PARAM), Variant::INT, features_value)) {
		return false;
	}
	const uint32_t features = uint32_t(features_value);
	if (!(features & Features::EXPRESSIBLE)) {
		return false;
	}

	// GpuPbrMaterial has no UV transform.
	Vector3 uv1_scale;
	Vector3 uv1_offset;
	if (!get_param(p_material, SNAME("uv1_scale"), Variant::VECTOR3, uv1_scale) || !get_param(p_material, SNAME("uv1_offset"), Variant::VECTOR3, uv1_offset) ||
			uv1_scale.x != 1.0f || uv1_scale.y != 1.0f || uv1_offset.x != 0.0f || uv1_offset.y != 0.0f) {
		return false;
	}

	const uint32_t filter = (features >> Features::TEXTURE_FILTER_SHIFT) & Features::FIELD_MASK;
	const bool repeat = features & Features::TEXTURE_REPEAT;
	RendererRD::TextureStorage *texture_storage = RendererRD::TextureStorage::get_singleton();
	// Without a texture the index stays invalid and the shaders use the factor alone, which is what Godot's default
	// texture for that slot gives (the one exception, multiplied emission, is handled below). A texture without an RD
	// texture is one Track B can't sample.
	auto request = [&](RID p_texture, bool p_srgb, uint32_t &r_index) -> bool {
		r_index = INVALID_TEXTURE;
		if (p_texture.is_null()) {
			return true;
		}
		const RID rd_texture = texture_storage->texture_get_rd_texture(p_texture, p_srgb);
		if (rd_texture.is_null()) {
			return false;
		}
		r_textures.push_back({ { rd_texture, filter, repeat }, &r_index });
		return true;
	};
	// BaseMaterial3D removes a texture's parameter when it has no texture.
	auto texture_param = [&](const StringName &p_name, RID &r_texture) {
		const Variant value = RendererRD::MaterialStorage::get_singleton()->material_get_param(p_material, p_name);
		r_texture = value.get_type() == Variant::RID ? RID(value) : RID();
		return value.get_type() == Variant::RID || value.get_type() == Variant::NIL;
	};

	Color albedo;
	RID albedo_texture;
	if (!get_param(p_material, SNAME("albedo"), Variant::COLOR, albedo) || !texture_param(SNAME("texture_albedo"), albedo_texture) ||
			!request(albedo_texture, true, r_material.tex_indices[0])) {
		return false;
	}
	const Color linear_albedo = albedo.srgb_to_linear();
	store_rgb(linear_albedo, 1.0f, r_material.base_color_factor);
	r_material.base_color_factor[3] = albedo.a;

	// Track B reads occlusion, roughness and metallic from the R, G and B of one texture, as ORMMaterial3D does. A
	// StandardMaterial3D fits when its metallic and roughness textures are one texture read that way (glTF's
	// metallic-roughness texture), with occlusion in its red channel or absent.
	// Godot applies occlusion to direct light too when ao_light_affect is above its default of 0; Track B can't.
	const bool ambient_occlusion = features & Features::AMBIENT_OCCLUSION;
	float ao_light_affect = 0.0f;
	if (ambient_occlusion && (!get_param(p_material, SNAME("ao_light_affect"), Variant::FLOAT, ao_light_affect) || ao_light_affect != 0.0f)) {
		return false;
	}
	RID orm_texture;
	float ao_strength = 0.0f;
	if (features & Features::ORM) {
		if (!texture_param(SNAME("texture_orm"), orm_texture)) {
			return false;
		}
		r_material.emissive_and_roughness[3] = 1.0f;
		r_material.metallic_ao_alpha[0] = 1.0f;
		ao_strength = ambient_occlusion ? 1.0f : 0.0f;
	} else {
		float roughness = 0.0f;
		float metallic = 0.0f;
		float specular = 0.0f;
		RID metallic_texture;
		RID roughness_texture;
		Vector4 metallic_channel;
		if (!get_param(p_material, SNAME("roughness"), Variant::FLOAT, roughness) || !get_param(p_material, SNAME("metallic"), Variant::FLOAT, metallic) ||
				!get_param(p_material, SNAME("specular"), Variant::FLOAT, specular) || !texture_param(SNAME("texture_metallic"), metallic_texture) ||
				!texture_param(SNAME("texture_roughness"), roughness_texture) ||
				!get_param(p_material, SNAME("metallic_texture_channel"), Variant::VECTOR4, metallic_channel)) {
			return false;
		}
		// Track B's F0 is 0.04, which is Godot's for the default specular of 0.5.
		if (!Math::is_equal_approx(specular, 0.5f)) {
			return false;
		}
		RID ao_texture;
		Vector4 ao_channel;
		if (ambient_occlusion && (!texture_param(SNAME("texture_ambient_occlusion"), ao_texture) ||
										 !get_param(p_material, SNAME("ao_texture_channel"), Variant::VECTOR4, ao_channel))) {
			return false;
		}

		if (metallic_texture.is_valid() || roughness_texture.is_valid()) {
			const uint32_t roughness_channel = (features >> Features::ROUGHNESS_CHANNEL_SHIFT) & Features::FIELD_MASK;
			if (metallic_texture != roughness_texture || metallic_channel != channel_mask(BaseMaterial3D::TEXTURE_CHANNEL_BLUE) ||
					roughness_channel != BaseMaterial3D::TEXTURE_CHANNEL_GREEN) {
				return false;
			}
			orm_texture = metallic_texture;
		}
		if (ao_texture.is_valid()) {
			if (ao_texture != orm_texture || ao_channel != channel_mask(BaseMaterial3D::TEXTURE_CHANNEL_RED)) {
				return false;
			}
			ao_strength = 1.0f;
		}
		r_material.emissive_and_roughness[3] = roughness;
		r_material.metallic_ao_alpha[0] = metallic;
	}
	if (!request(orm_texture, false, r_material.tex_indices[2])) {
		return false;
	}
	r_material.metallic_ao_alpha[1] = ao_strength;

	float normal_scale = 1.0f;
	RID normal_texture;
	if ((features & Features::NORMAL_MAP) &&
			(!get_param(p_material, SNAME("normal_scale"), Variant::FLOAT, normal_scale) || !texture_param(SNAME("texture_normal"), normal_texture))) {
		return false;
	}
	if (!request(normal_texture, false, r_material.tex_indices[1])) {
		return false;
	}
	r_material.metallic_ao_alpha[3] = normal_scale;

	// Track B multiplies the emission colour by the texture. Godot's default operator adds them, which matches only
	// without a texture, where Godot samples black. Unshaded, Godot draws the albedo alone.
	RID emission_texture;
	if ((features & Features::EMISSION) && !(features & Features::UNSHADED)) {
		Color emission;
		float emission_energy = 0.0f;
		if (!get_param(p_material, SNAME("emission"), Variant::COLOR, emission) || !get_param(p_material, SNAME("emission_energy"), Variant::FLOAT, emission_energy) ||
				!texture_param(SNAME("texture_emission"), emission_texture)) {
			return false;
		}
		const bool multiply = features & Features::EMISSION_MULTIPLY;
		if (emission_texture.is_valid() && !multiply) {
			return false;
		}
		const bool black = multiply && emission_texture.is_null();
		store_rgb(emission.srgb_to_linear(), black ? 0.0f : emission_energy, r_material.emissive_and_roughness);
	}
	if (!request(emission_texture, true, r_material.tex_indices[3])) {
		return false;
	}

	if (features & Features::ALPHA_SCISSOR) {
		if (!get_param(p_material, SNAME("alpha_scissor_threshold"), Variant::FLOAT, r_material.metallic_ao_alpha[2])) {
			return false;
		}
		r_material.flags |= FLAG_ALPHA_TEST;
	}
	r_material.flags |= (features & Features::DOUBLE_SIDED) ? FLAG_DOUBLE_SIDED : 0;
	r_material.flags |= (features & Features::UNSHADED) ? FLAG_UNSHADED : 0;
	r_material.flags |= orm_texture.is_valid() ? FLAG_USE_ORM_PACKED : 0;
	return true;
}

// All of a material's textures get slots, or none do.
bool PrismTrackBMaterials::_assign_slots(TextureRequests &p_textures) {
	uint32_t new_slots = 0;
	for (uint32_t i = 0; i < p_textures.size(); i++) {
		bool seen = slot_indices.has(p_textures[i].slot);
		for (uint32_t j = 0; j < i && !seen; j++) {
			seen = p_textures[j].slot == p_textures[i].slot;
		}
		new_slots += seen ? 0 : 1;
	}
	if (texture_slots.size() + new_slots > TEXTURE_SLOTS) {
		return false;
	}

	for (TextureRequest &texture : p_textures) {
		if (const uint32_t *slot = slot_indices.getptr(texture.slot)) {
			*texture.index = *slot;
		} else {
			*texture.index = texture_slots.size();
			slot_indices.insert(texture.slot, *texture.index);
			texture_slots.push_back(texture.slot);
		}
	}
	return true;
}
