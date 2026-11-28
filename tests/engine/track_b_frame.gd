extends SceneTree
# Renders a small lit scene and saves one frame as a PNG, so tests/engine/run_track_b.sh can compare Track B's modes.
# User arguments: --out=<png path> (required), --msaa (renders with 2x MSAA, which Track B leaves to Forward+).
# The frame is the window's size, so pass --resolution.

const CAPTURE_FRAME := 10

var out_path := ""
var frames := 0


func _initialize() -> void:
	var msaa := false
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with("--out="):
			out_path = argument.trim_prefix("--out=")
		elif argument == "--msaa":
			msaa = true
	if out_path.is_empty():
		printerr("FAILED: no --out=<png path> given")
		quit(1)
		return

	if msaa:
		root.msaa_3d = Viewport.MSAA_2X
	_build_scene()


func _process(_delta: float) -> bool:
	if out_path.is_empty():
		return true
	frames += 1
	if frames < CAPTURE_FRAME:
		return false
	var image := root.get_texture().get_image()
	image.convert(Image.FORMAT_RGB8)
	var error := image.save_png(out_path)
	if error != OK:
		printerr("FAILED: could not save %s (error %d)" % [out_path, error])
		quit(1)
		return true
	print("TRACK_B_FRAME: saved ", out_path)
	quit(0)
	return true


# Opaque, alpha-scissor and alpha-blended surfaces under a shadowed sun and an omni light: the kinds Track B will
# claim and the kinds it will leave to Forward+.
func _build_scene() -> void:
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.1, 0.12, 0.16)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.25, 0.25, 0.3)
	var world_environment := WorldEnvironment.new()
	world_environment.environment = environment
	root.add_child(world_environment)

	var sun := DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.rotation_degrees = Vector3(-50.0, 30.0, 0.0)
	root.add_child(sun)

	var lamp := OmniLight3D.new()
	lamp.light_color = Color(1.0, 0.6, 0.3)
	lamp.omni_range = 4.0
	lamp.position = Vector3(1.0, 1.5, 1.5)
	root.add_child(lamp)

	var camera := Camera3D.new()
	root.add_child(camera)
	camera.look_at_from_position(Vector3(0.0, 3.0, 6.0), Vector3(0.0, 0.6, 0.0))

	var plane := PlaneMesh.new()
	plane.size = Vector2(8.0, 8.0)
	_add_mesh(plane, Vector3.ZERO, _color_material(Color(0.6, 0.6, 0.55)))

	var box := _add_mesh(BoxMesh.new(), Vector3(-1.8, 0.5, 0.0), _color_material(Color(0.8, 0.3, 0.1)))
	box.rotation_degrees.y = 30.0
	_add_mesh(SphereMesh.new(), Vector3(1.8, 0.5, 0.0), _color_material(Color(0.2, 0.7, 0.3)))

	var cutout := _color_material(Color.WHITE)
	cutout.albedo_texture = _stripe_texture()
	cutout.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	cutout.cull_mode = BaseMaterial3D.CULL_DISABLED
	var quad := QuadMesh.new()
	quad.size = Vector2(1.5, 1.5)
	_add_mesh(quad, Vector3(0.0, 0.9, -0.8), cutout)

	var glass := _color_material(Color(0.3, 0.5, 1.0, 0.4))
	glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_add_mesh(SphereMesh.new(), Vector3(0.0, 0.5, 1.2), glass)


func _add_mesh(mesh: Mesh, position: Vector3, material: Material) -> MeshInstance3D:
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.position = position
	instance.material_override = material
	root.add_child(instance)
	return instance


func _color_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	return material


# Opaque and fully transparent vertical stripes, for the alpha-scissor quad.
func _stripe_texture() -> ImageTexture:
	var image := Image.create(16, 16, false, Image.FORMAT_RGBA8)
	for y in 16:
		for x in 16:
			image.set_pixel(x, y, Color(0.9, 0.85, 0.2, 1.0 if ((x >> 2) & 1) == 0 else 0.0))
	return ImageTexture.create_from_image(image)
