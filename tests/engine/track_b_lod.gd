extends Node
# The main scene of run_track_b_lod.sh's throwaway project, run in the custom editor binary on Vulkan. Unshaded
# instances of the meshes in res://lod.glb (imported with Track B's cluster LOD hierarchy): a bumpy terrain strip
# running far from the camera, so its near clusters draw finer levels than its far ones, and a closed, dense sphere
# beside it. Track B owns both. A flat plane wouldn't do: it simplifies without error, so its coarsest level is right
# at any distance.
#
# User arguments:
#   --make-glb=<path>     write the meshes to a .glb and quit.
#   --threshold=<pixels>  the viewport's mesh_lod_threshold (default 1): larger draws coarser levels.
#   --meshes=<path>       write each mesh's RID with its meshlet counts (every level, full detail) as JSON.
#   --screenshot=<path>   save the last frame as raw RGBA8 rows.
# Prints TRACK_B_LOD: DONE when it's finished.

const SETTLE_FRAMES := 8


func _ready() -> void:
	var args := {}
	for arg in OS.get_cmdline_user_args():
		var parts := arg.trim_prefix("--").split("=", true, 1)
		args[parts[0]] = parts[1] if parts.size() > 1 else ""

	if args.has("make-glb"):
		_make_glb(args["make-glb"])
		get_tree().quit()
		return

	var meshes := {}
	var imported: Node = (load("res://lod.glb") as PackedScene).instantiate()
	for node: MeshInstance3D in imported.find_children("*", "MeshInstance3D", true, false):
		meshes[String(node.name)] = node.mesh
	imported.free()

	get_viewport().mesh_lod_threshold = float(args.get("threshold", "1"))
	var camera := Camera3D.new()
	camera.fov = 60.0
	add_child(camera)
	camera.look_at_from_position(Vector3(0, 1.5, 4), Vector3(0, 0, -6))

	# The terrain runs from just in front of the camera 60 units into the distance.
	_add(meshes["Terrain"], Color(0.2, 0.4, 1.0), Transform3D(Basis(), Vector3(0, 0, -26)))
	_add(meshes["Sphere"], Color(1.0, 0.3, 0.2), Transform3D(Basis().scaled(Vector3(2, 2, 2)), Vector3(-2.5, 1.5, -6)))

	for i in SETTLE_FRAMES:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw

	if args.has("screenshot"):
		var image := get_viewport().get_texture().get_image()
		image.convert(Image.FORMAT_RGBA8)
		FileAccess.open(args["screenshot"], FileAccess.WRITE).store_buffer(image.get_data())
	if args.has("meshes"):
		var counts := {}
		for mesh_name: String in ["Terrain", "Sphere"]:
			var mesh: ArrayMesh = meshes[mesh_name]
			var data: PackedByteArray = (mesh.get("_surfaces") as Array)[0]["prism_track_b"]
			counts[str(mesh.get_rid().get_id())] = {"name": mesh_name, "meshlets": data.decode_u32(4), "lod0": data.decode_u32(16)}
		FileAccess.open(args["meshes"], FileAccess.WRITE).store_string(JSON.stringify(counts, "", true, true))
	print("TRACK_B_LOD: DONE")
	get_tree().quit()


func _add(mesh: Mesh, color: Color, transform: Transform3D) -> void:
	var material := StandardMaterial3D.new()
	material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	material.albedo_color = color
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.transform = transform
	add_child(instance)


func _make_glb(path: String) -> void:
	var root := Node3D.new()
	root.name = "Meshes"
	var sphere := SphereMesh.new()
	sphere.radial_segments = 96
	sphere.rings = 48
	for entry: Array in [["Terrain", _terrain()], ["Sphere", sphere]]:
		var instance := MeshInstance3D.new()
		instance.name = entry[0]
		instance.mesh = entry[1]
		root.add_child(instance)
		instance.owner = root
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var err := document.append_from_scene(root, state)
	if err == OK:
		err = document.write_to_filesystem(state, path)
	root.free()
	print("TRACK_B_LOD: wrote %s (%s)" % [path, error_string(err)])


# A 12 x 60 strip of rolling bumps, 64 x 256 quads, wound clockwise from above (Godot's front face).
func _terrain() -> ArrayMesh:
	const COLUMNS := 64
	const ROWS := 256
	var tool := SurfaceTool.new()
	tool.begin(Mesh.PRIMITIVE_TRIANGLES)
	for row in ROWS + 1:
		for column in COLUMNS + 1:
			var x := (float(column) / COLUMNS - 0.5) * 12.0
			var z := (float(row) / ROWS - 0.5) * 60.0
			tool.set_uv(Vector2(float(column) / COLUMNS, float(row) / ROWS))
			tool.add_vertex(Vector3(x, 0.4 * sin(x * 1.3) * cos(z * 0.7) + 0.15 * sin(z * 2.9 + x), z))
	for row in ROWS:
		for column in COLUMNS:
			var a := row * (COLUMNS + 1) + column
			var b := a + 1
			var c := a + COLUMNS + 1
			var d := c + 1
			for index in [a, b, c, b, d, c]:
				tool.add_index(index)
	tool.generate_normals()
	return tool.commit()
