extends Node
# The main scene of run_track_b_shade.sh's throwaway project, run in the custom editor binary on Vulkan. It lights
# shaded StandardMaterial3D instances of the meshes in res://meshes.glb (imported with Track B meshlets) with a sun,
# fog and volumetric fog. Track B owns a normal-mapped sphere, a mirrored torus that turns every frame and reads its
# roughness and metallic from a texture, a two-sided plane seen from behind, and a mirrored two-sided plane seen from
# the front, whose normal Forward+ flips (a mirrored instance only swaps its cull mode). It can't own a rim-lit
# sphere, so Forward+ keeps that one. TAA is on, so Forward+ writes velocity, and SSAO is on, so it keeps
# normal_roughness. The camera moves and the torus turns every frame up to the last, so whichever frame a dump ends
# on has motion in it.
#
# Run it with --prism-trackb-own=none for Forward+'s own buffers and without for Track B's: the dumps of the two
# runs' last frames are what check_track_b_shade.py compares. Prints TRACK_B_SHADE: DONE when it's finished.

const FRAMES := 16

var _meshes := {}
var _camera: Camera3D
var _torus: MeshInstance3D


func _ready() -> void:
	var imported: Node = (load("res://meshes.glb") as PackedScene).instantiate()
	for node: MeshInstance3D in imported.find_children("*", "MeshInstance3D", true, false):
		_meshes[String(node.name)] = node.mesh
	imported.free()

	# Track B draws every mesh at full detail, so Forward+ has to as well for the two to match.
	get_viewport().mesh_lod_threshold = 0.0
	get_viewport().use_taa = true

	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.3, 0.35, 0.4)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.4, 0.45, 0.5)
	environment.ssao_enabled = true
	environment.fog_enabled = true
	environment.fog_density = 0.02
	environment.volumetric_fog_enabled = true
	environment.volumetric_fog_density = 0.01
	var world := WorldEnvironment.new()
	world.environment = environment
	add_child(world)

	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.8, 0.6, 0)
	add_child(sun)

	_camera = Camera3D.new()
	_camera.position = Vector3(-0.4, 0.5, 10)
	_camera.fov = 60.0
	add_child(_camera)

	var facing := Basis(Vector3.RIGHT, PI / 2)  # Turns the Grid plane (+Y up) to face the camera.
	var sphere := _add("Sphere", Transform3D(Basis().scaled(Vector3(2.5, 2.5, 2.5)), Vector3(-4, 1.5, 0)))
	sphere.albedo_color = Color(0.8, 0.3, 0.2)
	sphere.roughness = 0.35
	sphere.metallic = 0.4
	sphere.normal_enabled = true
	sphere.normal_scale = 0.8
	sphere.normal_texture = _bump_texture()

	var torus_material := _add("Torus", Transform3D(facing.scaled(Vector3(-1.2, 1.2, 1.2)), Vector3(0, 1.5, 0)))
	torus_material.albedo_color = Color(0.2, 0.7, 0.3)
	torus_material.roughness_texture = _roughness_metallic_texture()
	torus_material.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
	torus_material.metallic = 1.0
	torus_material.metallic_texture = torus_material.roughness_texture
	torus_material.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
	_torus = get_child(get_child_count() - 1)

	# Seen from behind, so only a two-sided material shows it.
	var back := _add("Grid", Transform3D(Basis(Vector3.RIGHT, -PI / 2).scaled(Vector3(0.4, 0.4, 0.4)), Vector3(-4, -2.5, 0)))
	back.albedo_color = Color(0.9, 0.9, 0.2)
	back.roughness = 0.8
	back.cull_mode = BaseMaterial3D.CULL_DISABLED

	var mirrored := _add("Grid", Transform3D(facing.scaled(Vector3(-0.4, 0.4, 0.4)), Vector3(4, 2.5, 0)))
	mirrored.albedo_color = Color(0.3, 0.4, 0.9)
	mirrored.roughness = 0.5
	mirrored.cull_mode = BaseMaterial3D.CULL_DISABLED

	var rim := _add("Sphere", Transform3D(Basis().scaled(Vector3(1.5, 1.5, 1.5)), Vector3(3.5, -1.5, 0)))
	rim.rim_enabled = true

	for i in FRAMES:
		await get_tree().process_frame
	print("TRACK_B_SHADE: DONE")
	get_tree().quit()


func _process(_delta: float) -> void:
	_camera.position.x += 0.05
	_torus.rotate_object_local(Vector3.UP, 0.05)


func _add(mesh_name: String, transform: Transform3D) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	var instance := MeshInstance3D.new()
	instance.mesh = _meshes[mesh_name]
	instance.material_override = material
	instance.transform = transform
	add_child(instance)
	return material


# Gentle bumps, so the normal map's mip levels barely differ.
func _bump_texture() -> ImageTexture:
	var image := Image.create(64, 64, false, Image.FORMAT_RGBA8)
	for y in 64:
		for x in 64:
			image.set_pixel(x, y, Color(0.5 + 0.25 * sin(x * TAU / 32.0), 0.5 + 0.25 * cos(y * TAU / 32.0), 1.0))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


# Roughness in green, from 0.2 to 0.9 across U; metallic in blue, from 0.1 to 0.6 down V.
func _roughness_metallic_texture() -> ImageTexture:
	var image := Image.create(32, 32, false, Image.FORMAT_RGBA8)
	for y in 32:
		for x in 32:
			image.set_pixel(x, y, Color(1.0, 0.2 + 0.7 * x / 31.0, 0.1 + 0.5 * y / 31.0))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)
