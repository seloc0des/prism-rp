extends Node
# The main scene of run_track_b_scene.sh's throwaway project, run in the custom editor binary on Vulkan. It places
# instances of the meshes in res://meshes.glb (imported with Track B meshlets) in front of the camera, some that
# Track B should own and some it has to leave to Forward+, renders a few frames, then prints how many objects
# Forward+ drew and quits.
#
# User arguments:
#   --expected=<path>   write what Track B should own, and what its packed buffers should hold, as JSON;
#                       check_track_b_scene.py compares it with the renderer's --prism-trackb-dump.
#   --overflow          instead, 86 instances whose materials each sample three textures of their own: 85 fill
#                       255 of Track B's 256 texture slots, and the last one doesn't fit.
# Prints TRACK_B_SCENE_OBJECTS: <Forward+'s objects in the last frame>, then TRACK_B_SCENE: DONE.

const SETTLE_FRAMES := 10
const OVERFLOW_INSTANCES := 86
# PrismTrackBScene's instance flags and PrismTrackBMaterials' material flags (the Track B shaders' values).
const INSTANCE_VISIBLE := 1
const INSTANCE_TWO_SIDED := 2
const INSTANCE_ALPHA_TEST := 4
const MATERIAL_DOUBLE_SIDED := 1
const MATERIAL_ALPHA_TEST := 2
const MATERIAL_UNSHADED := 4
const MATERIAL_ORM := 8

var _meshes := {}
var _owned: Array[Dictionary] = []


func _ready() -> void:
	var args := {}
	for arg in OS.get_cmdline_user_args():
		var parts := arg.trim_prefix("--").split("=", true, 1)
		args[parts[0]] = parts[1] if parts.size() > 1 else ""

	var imported: Node = (load("res://meshes.glb") as PackedScene).instantiate()
	for node: MeshInstance3D in imported.find_children("*", "MeshInstance3D", true, false):
		_meshes[String(node.name)] = node.mesh
	imported.free()

	var camera := Camera3D.new()
	camera.position = Vector3(0, 0, 20)
	camera.fov = 70.0
	add_child(camera)

	if args.has("overflow"):
		_build_overflow()
	else:
		_build_scene()
	for i in SETTLE_FRAMES:
		await get_tree().process_frame

	if args.has("expected"):
		var expected := {"owned": _owned, "overflow": args.has("overflow"), "candidates": OVERFLOW_INSTANCES, "textures_each": 3}
		var file := FileAccess.open(args["expected"], FileAccess.WRITE)
		file.store_string(JSON.stringify(expected, "", true, true))
	var objects := get_viewport().get_render_info(Viewport.RENDER_INFO_TYPE_VISIBLE, Viewport.RENDER_INFO_OBJECTS_IN_FRAME)
	print("TRACK_B_SCENE_OBJECTS: %d" % objects)
	print("TRACK_B_SCENE: DONE")
	get_tree().quit()


func _build_scene() -> void:
	var albedo := _texture(Color(0.9, 0.6, 0.3, 0.8))
	var normal := _texture(Color(0.5, 0.5, 1.0))
	var orm := _texture(Color(1.0, 0.7, 0.2))
	var glow := _texture(Color(1.0, 0.9, 0.5))

	var plain := StandardMaterial3D.new()
	plain.albedo_color = Color(0.8, 0.3, 0.2)
	plain.roughness = 0.6
	plain.metallic = 0.25
	var other := StandardMaterial3D.new()

	# Everything GpuPbrMaterial holds: textures read the way glTF packs them, alpha scissor, multiplied emission,
	# and a filter and repeat other than the defaults.
	var textured := StandardMaterial3D.new()
	textured.albedo_texture = albedo
	textured.normal_enabled = true
	textured.normal_texture = normal
	textured.normal_scale = 0.7
	textured.metallic_texture = orm
	textured.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
	textured.roughness_texture = orm
	textured.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
	textured.ao_enabled = true
	textured.ao_texture = orm
	textured.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	textured.emission_enabled = true
	textured.emission = Color(0.2, 0.5, 0.9)
	textured.emission_energy_multiplier = 2.5
	textured.emission_operator = BaseMaterial3D.EMISSION_OP_MULTIPLY
	textured.emission_texture = glow
	textured.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	textured.alpha_scissor_threshold = 0.4
	textured.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	textured.texture_repeat = false

	var double_unshaded := StandardMaterial3D.new()
	double_unshaded.albedo_color = Color(0.1, 0.9, 0.4)
	double_unshaded.cull_mode = BaseMaterial3D.CULL_DISABLED
	double_unshaded.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	# Unshaded, Forward+ draws the albedo alone, so Track B has to drop the emission.
	double_unshaded.emission_enabled = true
	double_unshaded.emission = Color(0.5, 0.5, 0.5)

	var packed := ORMMaterial3D.new()
	packed.albedo_texture = albedo
	packed.orm_texture = orm
	packed.ao_enabled = true

	# Samples the ORM material's albedo texture the same way, so the two share its slot.
	var albedo_only := StandardMaterial3D.new()
	albedo_only.albedo_texture = albedo

	var added_glow := StandardMaterial3D.new()
	added_glow.emission_enabled = true
	added_glow.emission = Color(1.0, 0.5, 0.0)
	added_glow.emission_energy_multiplier = 3.0

	var linear := BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	var nearest := BaseMaterial3D.TEXTURE_FILTER_NEAREST
	var slot := func(tex: Texture2D, srgb: bool, filter: int, repeat: bool) -> Dictionary:
		return {"texture": str(RenderingServer.texture_get_rd_texture(tex.get_rid(), srgb).get_id()), "filter": filter, "repeat": repeat}

	_owned_instance("plain", "Sphere", plain, _place(0), INSTANCE_VISIBLE, _factors(plain, 0.0, 0.0, 1.0, 0))
	var mirrored := _place(1)
	mirrored.basis = mirrored.basis.scaled(Vector3(-1, 1, 1))
	_owned_instance("mirrored", "Sphere", plain, mirrored, INSTANCE_VISIBLE, _factors(plain, 0.0, 0.0, 1.0, 0))
	_owned_instance("textured", "Torus", textured, _place(2), INSTANCE_VISIBLE | INSTANCE_ALPHA_TEST,
			_factors(textured, 1.0, textured.alpha_scissor_threshold, textured.normal_scale, MATERIAL_ALPHA_TEST | MATERIAL_ORM,
				[slot.call(albedo, true, nearest, false), slot.call(normal, false, nearest, false),
				slot.call(orm, false, nearest, false), slot.call(glow, true, nearest, false)]))
	var grid := _place(3)
	grid.basis = Basis(Vector3.RIGHT, PI / 2).scaled(Vector3(0.4, 0.4, 0.4))
	_owned_instance("double_unshaded", "Grid", double_unshaded, grid, INSTANCE_VISIBLE | INSTANCE_TWO_SIDED,
			_factors(double_unshaded, 0.0, 0.0, 1.0, MATERIAL_DOUBLE_SIDED | MATERIAL_UNSHADED))
	var orm_factors := _factors(packed, 1.0, 0.0, 1.0, MATERIAL_ORM,
			[slot.call(albedo, true, linear, true), null, slot.call(orm, false, linear, true), null])
	_owned_instance("orm", "Sphere", packed, _place(4), INSTANCE_VISIBLE, orm_factors)
	_owned_instance("orm_shared", "Torus", packed, _place(5), INSTANCE_VISIBLE, orm_factors)
	_owned_instance("albedo_shared", "Sphere", albedo_only, _place(21), INSTANCE_VISIBLE,
			_factors(albedo_only, 0.0, 0.0, 1.0, 0, [slot.call(albedo, true, linear, true), null, null, null]))

	# A box surface Track B owns, and a line surface of the same mesh without meshlets.
	var mixed := _instance("Mixed", null, _place(6))
	mixed.set_surface_override_material(0, added_glow)
	mixed.set_surface_override_material(1, plain)
	_expect_owned("box", mixed, 0, added_glow, INSTANCE_VISIBLE, _factors(added_glow, 0.0, 0.0, 1.0, 0))

	# Each of these stays on Forward+, for the reason in its name.
	var alpha := StandardMaterial3D.new()
	alpha.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_instance("Sphere", alpha, _place(7))
	var shader := ShaderMaterial.new()
	shader.shader = Shader.new()
	shader.shader.code = "shader_type spatial;\nvoid fragment() { ALBEDO = vec3(0.5); }\n"
	_instance("Sphere", shader, _place(8))
	var rim := StandardMaterial3D.new()
	rim.rim_enabled = true
	_instance("Sphere", rim, _place(9))
	var uv_scale := StandardMaterial3D.new()
	uv_scale.uv1_scale = Vector3(2, 2, 1)
	_instance("Sphere", uv_scale, _place(10))
	var specular := StandardMaterial3D.new()
	specular.metallic_specular = 0.3
	_instance("Sphere", specular, _place(11))
	_instance("Sphere", plain, _place(12)).material_overlay = other
	var next_pass := StandardMaterial3D.new()
	next_pass.next_pass = other
	_instance("Sphere", next_pass, _place(13))
	_instance("Sphere", plain, _place(14)).transparency = 0.5
	var separate_ao := StandardMaterial3D.new()
	separate_ao.metallic_texture = orm
	separate_ao.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
	separate_ao.roughness_texture = orm
	separate_ao.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
	separate_ao.ao_enabled = true
	separate_ao.ao_texture = albedo
	_instance("Torus", separate_ao, _place(15))
	var added_texture := StandardMaterial3D.new()
	added_texture.emission_enabled = true
	added_texture.emission_texture = glow
	_instance("Sphere", added_texture, _place(16))
	var vertex_color := StandardMaterial3D.new()
	vertex_color.vertex_color_use_as_albedo = true
	_instance("Sphere", vertex_color, _place(17))
	_instance("Sphere", plain, _place(18)).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
	var ao_on_direct_light := ORMMaterial3D.new()
	ao_on_direct_light.orm_texture = orm
	ao_on_direct_light.ao_enabled = true
	ao_on_direct_light.ao_light_affect = 0.5
	_instance("Sphere", ao_on_direct_light, _place(22))

	var multimesh := MultiMesh.new()
	multimesh.transform_format = MultiMesh.TRANSFORM_3D
	multimesh.mesh = _meshes["Sphere"]
	multimesh.instance_count = 2
	multimesh.set_instance_transform(0, Transform3D())
	multimesh.set_instance_transform(1, Transform3D(Basis(), Vector3(1.2, 0, 0)))
	var multimesh_instance := MultiMeshInstance3D.new()
	multimesh_instance.multimesh = multimesh
	multimesh_instance.material_override = plain
	multimesh_instance.transform = _place(19)
	add_child(multimesh_instance)

	# The importer may or may not give the sphere a material of its own. Without one, Forward+ draws it with its
	# default material, which Track B leaves alone.
	var default_instance := _instance("Sphere", null, _place(20))
	var imported_material := (_meshes["Sphere"] as Mesh).surface_get_material(0) as BaseMaterial3D
	if imported_material != null:
		_expect_owned("default_material", default_instance, 0, imported_material, INSTANCE_VISIBLE, _factors(imported_material, 0.0, 0.0, 1.0, 0))


func _build_overflow() -> void:
	for i in OVERFLOW_INSTANCES:
		var material := StandardMaterial3D.new()
		var level := float(i) / OVERFLOW_INSTANCES
		material.albedo_texture = _texture(Color(level, 0.0, 0.0))
		material.normal_enabled = true
		material.normal_texture = _texture(Color(0.5, 0.5, 1.0 - level * 0.5))
		material.emission_enabled = true
		material.emission_operator = BaseMaterial3D.EMISSION_OP_MULTIPLY
		material.emission_texture = _texture(Color(0.0, level, 1.0))
		var column := i % 13
		var row := i / 13
		var instance := _instance("Sphere", material, Transform3D(Basis().scaled(Vector3(0.6, 0.6, 0.6)), Vector3(-12 + column * 2, -6 + row * 2, 0)))
		instance.name = "Overflow%d" % i


# Slot n of an 8 x 3 grid in front of the camera.
func _place(slot: int) -> Transform3D:
	return Transform3D(Basis(), Vector3(-14 + (slot % 8) * 4, 5 - (slot / 8) * 5, 0))


func _instance(mesh_name: String, material: Material, transform: Transform3D) -> MeshInstance3D:
	var instance := MeshInstance3D.new()
	instance.mesh = _meshes[mesh_name]
	instance.material_override = material
	instance.transform = transform
	add_child(instance)
	return instance


func _owned_instance(label: String, mesh_name: String, material: BaseMaterial3D, transform: Transform3D, flags: int, factors: Dictionary) -> void:
	_expect_owned(label, _instance(mesh_name, material, transform), 0, material, flags, factors)


func _expect_owned(label: String, instance: MeshInstance3D, surface: int, material: BaseMaterial3D, flags: int, factors: Dictionary) -> void:
	var data: PackedByteArray = (instance.mesh.get("_surfaces") as Array)[surface]["prism_track_b"]
	# After the 32-byte header, meshlets and their LOD records, meshlet vertices and triangles, each vertex has a
	# position and its attributes.
	var vertex_bytes := data.size() - 32 - data.decode_u32(4) * (64 + 48) - (data.decode_u32(8) + data.decode_u32(12)) * 4
	var t := instance.global_transform
	_owned.append({
		"label": label,
		"mesh": str(instance.mesh.get_rid().get_id()),
		"surface": surface,
		"material": str(material.get_rid().get_id()),
		"basis_and_origin": [t.basis.x.x, t.basis.x.y, t.basis.x.z, t.basis.y.x, t.basis.y.y, t.basis.y.z,
				t.basis.z.x, t.basis.z.y, t.basis.z.z, t.origin.x, t.origin.y, t.origin.z],
		# Track B draws full detail until culling picks a level: the header's full-detail meshlet count.
		"meshlet_count": data.decode_u32(16),
		"vertex_count": vertex_bytes / (16 + 48),
		"flags": flags,
		"material_values": factors,
	})


# What GpuPbrMaterial should hold for a material, from its properties. ORMMaterial3D ignores the roughness and
# metallic factors; textures lists the four slots (albedo, normal, ORM, emissive), null for none.
func _factors(material: BaseMaterial3D, ao_strength: float, alpha_cutoff: float, normal_scale: float, flags: int, textures: Array = [null, null, null, null]) -> Dictionary:
	var orm := material is ORMMaterial3D
	var base := material.albedo_color.srgb_to_linear()
	var emits := material.emission_enabled and material.shading_mode != BaseMaterial3D.SHADING_MODE_UNSHADED
	var emission := material.emission.srgb_to_linear() if emits else Color(0, 0, 0)
	var black := material.emission_operator == BaseMaterial3D.EMISSION_OP_MULTIPLY and material.emission_texture == null
	return {
		"base_color": [base.r, base.g, base.b, material.albedo_color.a],
		"emission": [emission.r, emission.g, emission.b],
		"emission_energy": 0.0 if black or not emits else material.emission_energy_multiplier,
		"roughness": 1.0 if orm else material.roughness,
		"metallic": 1.0 if orm else material.metallic,
		"ao_strength": ao_strength,
		"alpha_cutoff": alpha_cutoff,
		"normal_scale": normal_scale,
		"flags": flags,
		"textures": textures,
	}


func _texture(color: Color) -> ImageTexture:
	var image := Image.create(4, 4, true, Image.FORMAT_RGBA8)
	image.fill(color)
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)
