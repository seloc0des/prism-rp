extends Node
# The main scene of run_track_b_raster.sh's throwaway project, run in the custom editor binary on Vulkan. It places
# unshaded instances of the meshes in res://meshes.glb (imported with Track B meshlets), each its own colour, in
# front of the camera: a sphere, a mirrored torus, a plane whose alpha-scissor texture hides its left half, a
# two-sided plane seen from behind, and a wall with a sphere hidden behind it. Track B owns all of them. With Track B
# off, Forward+ draws them, and the screenshot says which instance covers each pixel.
#
# A plane beside the camera shows only its back, and Forward+ culls it; the triangles that reach behind the camera
# are the ones Track B's mesh shader has to cull without dividing by w.
#
# User arguments:
#   --expected=<path>     write each instance's label, material and colour as JSON.
#   --screenshot=<path>   save the last frame as raw RGBA8 rows (its size is in the JSON).
#   --orthographic        an orthographic camera instead.
#   --mirror-camera       a camera with a negative scale, which Track B leaves to Forward+.
#   --reveal              hide the wall for the last frames, so the sphere behind it appears.
# Prints TRACK_B_RASTER: DONE when it's finished.

const SETTLE_FRAMES := 8

var _meshes := {}
var _instances: Array[Dictionary] = []
var _wall: MeshInstance3D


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
	var camera := Camera3D.new()
	camera.position = Vector3(0, 0, 10)
	camera.fov = 60.0
	if args.has("orthographic"):
		camera.projection = Camera3D.PROJECTION_ORTHOGONAL
		camera.size = 13.0
	if args.has("mirror-camera"):
		camera.scale = Vector3(-1, 1, 1)
	add_child(camera)

	var facing := Basis(Vector3.RIGHT, PI / 2)  # Turns the Grid plane (+Y up) to face the camera.
	_add("sphere", "Sphere", Color(1, 0, 0), Transform3D(Basis().scaled(Vector3(2.5, 2.5, 2.5)), Vector3(-4, 1.5, 0)))
	_add("mirrored_torus", "Torus", Color(0, 1, 0), Transform3D(facing.scaled(Vector3(-1.2, 1.2, 1.2)), Vector3(0, 1.5, 0)))
	var masked := _add("masked_plane", "Grid", Color(0, 0, 1), Transform3D(facing.scaled(Vector3(0.4, 0.4, 0.4)), Vector3(4, 1.5, 0)))
	masked.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	masked.albedo_texture = _half_texture()
	masked.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	# Seen from behind, so only a two-sided material shows it.
	var back := _add("two_sided_plane", "Grid", Color(1, 1, 0), Transform3D(Basis(Vector3.RIGHT, -PI / 2).scaled(Vector3(0.4, 0.4, 0.4)), Vector3(-4, -2.5, 0)))
	back.cull_mode = BaseMaterial3D.CULL_DISABLED
	# Wide enough that the Hi-Z test, which is conservative at coarse mips, proves the sphere behind it hidden. Its
	# corner shows through the alpha-tested plane's transparent half.
	_add("wall", "Grid", Color(1, 0, 1), Transform3D(facing.scaled(Vector3(1.2, 1.2, 1.2)), Vector3(2.5, -2.5, -1)))
	_wall = get_child(get_child_count() - 1)
	_add("hidden_sphere", "Sphere", Color(0, 1, 1), Transform3D(Basis().scaled(Vector3(1.5, 1.5, 1.5)), Vector3(2.5, -2.5, -6)),
			args.has("reveal"))
	# Its normal faces +X, away from the camera, and it runs from in front of the camera to behind it. The uneven
	# scale turns off the meshlets' normal-cone test, so its triangles reach the mesh shader.
	_add("near_back_face", "Grid", Color(1, 0.5, 0), Transform3D(Basis(Vector3.BACK, -PI / 2).scaled(Vector3(1, 1.5, 3)), Vector3(0.1, 0, 10)),
			false)

	# Faces an orthographic camera, but away from a ray from the camera's position, which is what the meshlets'
	# normal-cone test would look along. So it shows only in the orthographic runs, and only if that test is off there.
	var tilted := Basis(Quaternion(Vector3.UP, Vector3(0.8, 0, 0.6).normalized())).scaled(Vector3(0.5, 0.5, 0.5))
	_add("ortho_plane", "Grid", Color(0.5, 0, 1), Transform3D(tilted, Vector3(8, -1, 0)), args.has("orthographic"))

	for i in SETTLE_FRAMES:
		await get_tree().process_frame
	if args.has("reveal"):
		_wall.visible = false
		for i in 3:
			await get_tree().process_frame
	await RenderingServer.frame_post_draw

	var image := get_viewport().get_texture().get_image()
	image.convert(Image.FORMAT_RGBA8)
	if args.has("screenshot"):
		FileAccess.open(args["screenshot"], FileAccess.WRITE).store_buffer(image.get_data())
	if args.has("expected"):
		var expected := {"width": image.get_width(), "height": image.get_height(), "instances": _instances}
		FileAccess.open(args["expected"], FileAccess.WRITE).store_string(JSON.stringify(expected, "", true, true))
	print("TRACK_B_RASTER: DONE")
	get_tree().quit()


# An unshaded instance in one colour, which the screenshot reads back as the instance's label.
func _add(label: String, mesh_name: String, color: Color, transform: Transform3D, visible := true) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = color
	var instance := MeshInstance3D.new()
	instance.mesh = _meshes[mesh_name]
	instance.material_override = material
	instance.transform = transform
	add_child(instance)
	_instances.append({"label": label, "material": str(material.get_rid().get_id()), "color": [color.r8, color.g8, color.b8], "visible": visible})
	return material


# Opaque white on the right half, transparent on the left.
func _half_texture() -> ImageTexture:
	var image := Image.create(16, 16, false, Image.FORMAT_RGBA8)
	image.fill(Color(1, 1, 1, 1))
	image.fill_rect(Rect2i(0, 0, 8, 16), Color(1, 1, 1, 0))
	return ImageTexture.create_from_image(image)
