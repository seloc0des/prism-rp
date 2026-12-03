extends Node
# The main scene of run_track_b_shadows.sh's throwaway project, run in the custom editor binary on Vulkan. One
# shadowed light shines on two casters Track B owns, a sphere and a plane whose alpha-scissor texture hides its left
# half, both from res://meshes.glb (imported with Track B meshlets). Their shadows fall on a floor and a back wall built
# here from primitive meshes, which have no meshlets, so Forward+ draws them. Track B takes its surfaces out of the
# colour pass only, so Godot's shadow passes still draw them, and the receivers should come out exactly as they do
# when Forward+ draws everything.
#
# Nothing moves, TAA is off and there's no SSAO, SSIL, SSR or glow, so no receiver pixel depends on another pixel's
# normal, depth or colour, which Track B's surfaces write slightly differently from Forward+.
#
# User arguments:
#   --light=<directional|omni|spot>   the light (default directional).
#   --no-shadows                      the light casts no shadows, to show where the shadows fall.
# Prints TRACK_B_SHADOWS: DONE when it's finished.

const FRAMES := 10

var _meshes := {}


func _ready() -> void:
	var args := {}
	for arg in OS.get_cmdline_user_args():
		var parts := arg.trim_prefix("--").split("=", true, 1)
		args[parts[0]] = parts[1] if parts.size() > 1 else ""

	var imported: Node = (load("res://meshes.glb") as PackedScene).instantiate()
	for node: MeshInstance3D in imported.find_children("*", "MeshInstance3D", true, false):
		_meshes[String(node.name)] = node.mesh
	imported.free()

	# Track B draws every mesh at full detail, so Forward+ has to as well for the two to match.
	get_viewport().mesh_lod_threshold = 0.0

	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.3, 0.35, 0.4)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.1, 0.1, 0.12)
	var world := WorldEnvironment.new()
	world.environment = environment
	add_child(world)

	var light := _light(args.get("light", "directional"))
	light.shadow_enabled = not args.has("no-shadows")
	add_child(light)

	var camera := Camera3D.new()
	camera.fov = 60.0
	add_child(camera)
	camera.look_at_from_position(Vector3(0, 3.5, 5.5), Vector3(0, 0.8, -0.5))

	var floor_mesh := PlaneMesh.new()
	floor_mesh.size = Vector2(16, 16)
	_add_receiver(floor_mesh, Transform3D.IDENTITY)
	var wall_mesh := PlaneMesh.new()
	wall_mesh.size = Vector2(16, 8)
	_add_receiver(wall_mesh, Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 4, -4)))

	var sphere := _add_caster("Sphere", Transform3D(Basis().scaled(Vector3(2, 2, 2)), Vector3(-2.6, 1.2, 0)))
	sphere.albedo_color = Color(0.8, 0.3, 0.2)
	var facing := Basis(Vector3.RIGHT, PI / 2)  # Turns the Grid plane (+Y up) to face the camera.
	var masked := _add_caster("Grid", Transform3D(facing.scaled(Vector3(0.3, 0.3, 0.3)), Vector3(2.6, 1.2, 0)))
	masked.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	masked.albedo_texture = _half_texture()
	masked.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	masked.cull_mode = BaseMaterial3D.CULL_DISABLED

	for i in FRAMES:
		await get_tree().process_frame
	print("TRACK_B_SHADOWS: DONE")
	get_tree().quit()


# The sun shines from in front and to the right, and the omni and spot from between the casters, so their shadows land on the floor
# and the wall, the sphere's in the left half of the frame and the plane's in the right.
func _light(kind: String) -> Light3D:
	match kind:
		"omni":
			var omni := OmniLight3D.new()
			omni.position = Vector3(0, 2.5, 1.5)
			omni.omni_range = 20.0
			omni.light_energy = 3.0
			return omni
		"spot":
			var spot := SpotLight3D.new()
			spot.spot_range = 20.0
			spot.spot_angle = 60.0
			spot.light_energy = 4.0
			spot.transform = Transform3D.IDENTITY.looking_at(Vector3(0, -3, -4.5)).translated(Vector3(0, 3, 2.5))
			return spot
		"directional":
			var sun := DirectionalLight3D.new()
			sun.rotation = Vector3(deg_to_rad(-40), deg_to_rad(45), 0)
			return sun
	push_error("unknown --light=%s" % kind)
	get_tree().quit(1)
	return DirectionalLight3D.new()


func _add_receiver(mesh: PrimitiveMesh, transform: Transform3D) -> void:
	var material := StandardMaterial3D.new()
	material.albedo_color = Color(0.8, 0.8, 0.75)
	material.roughness = 0.9
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.transform = transform
	add_child(instance)


func _add_caster(mesh_name: String, transform: Transform3D) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	var instance := MeshInstance3D.new()
	instance.mesh = _meshes[mesh_name]
	instance.material_override = material
	instance.transform = transform
	add_child(instance)
	return material


# Opaque white on the right half, transparent on the left.
func _half_texture() -> ImageTexture:
	var image := Image.create(16, 16, false, Image.FORMAT_RGBA8)
	image.fill(Color(1, 1, 1, 1))
	image.fill_rect(Rect2i(0, 0, 8, 16), Color(1, 1, 1, 0))
	return ImageTexture.create_from_image(image)
