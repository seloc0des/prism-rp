extends PrismBenchmarkRig
## Gate 3's stress scene: over 15M triangles in view for Track B, from instances of the dense meshes that
## tools/make_meshlet_stress.py writes to benchmarks/meshes/meshlet_stress.glb (run it before importing the project).
## A colonnade runs down a valley strewn with boulders and rocks, near ones hiding far ones, with a band of bushes in
## front for Track B's alpha-tested path. Every instance is a plain MeshInstance3D with a StandardMaterial3D as its
## material_override (four materials, shared), which Track B owns when forced on (it doesn't take MultiMesh).
##
## Extra arguments:
##   --prism-stress-scale=<s>     multiplies every instance count (at least one of each mesh); 0.005 gives one of each.
##   --prism-stress-table=<path>  writes each mesh's RID, triangle count and instance count as JSON, so
##                                tests/check_meshlet_stress.py can add up the triangles Track B's dump says it owns.

const MESHES_PATH := "res://benchmarks/meshes/meshlet_stress.glb"
## Instances of each mesh at scale 1, and the range of their uniform scale. 16.85M triangles in all.
const LAYOUT := {
	"Boulder": {"count": 30, "scale": Vector2(1.4, 2.6)},
	"RockA": {"count": 20, "scale": Vector2(0.6, 1.4)},
	"RockB": {"count": 20, "scale": Vector2(0.6, 1.4)},
	"Column": {"count": 12, "scale": Vector2(1.0, 1.0)},
	"Bush": {"count": 150, "scale": Vector2(0.6, 1.2)},
}

var stress_scale := 1.0
var stress_table_out := ""


func _init() -> void:
	base_camera_position = Vector3(0.0, 5.5, 18.0)
	camera_look_target = Vector3(0.0, 1.5, -6.0)
	camera_fov = 60.0
	orbit_amplitude = Vector3(0.6, 0.15, 0.4)
	orbit_frequency_hz = 0.2


func _build_benchmark_scene() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--prism-stress-scale="):
			stress_scale = maxf(arg.get_slice("=", 1).to_float(), 0.0)
		elif arg.begins_with("--prism-stress-table="):
			stress_table_out = arg.get_slice("=", 1)

	if world_environment != null and world_environment.environment != null:
		var env := world_environment.environment
		env.volumetric_fog_enabled = true
		env.volumetric_fog_density = 0.012
		env.volumetric_fog_albedo = Color(0.85, 0.88, 0.92)

	var sun := DirectionalLight3D.new()
	sun.name = "ValleySun"
	sun.rotation_degrees = Vector3(-42.0, 38.0, 0.0)
	sun.light_color = Color(1.0, 0.95, 0.86)
	sun.light_energy = 3.0
	sun.shadow_enabled = true
	add_child(sun)

	add_box(self, "ValleyFloor", Vector3(80.0, 0.2, 80.0), Vector3(0.0, -0.1, -10.0), create_pbr_material(Color(0.32, 0.29, 0.24), 0.95))

	var meshes := _load_meshes()
	if meshes.is_empty():
		return
	var rng := RandomNumberGenerator.new()
	rng.seed = 2026_1203
	var stone := _stone_material(Color(0.55, 0.52, 0.48))
	var dark_stone := _stone_material(Color(0.38, 0.36, 0.34))
	var marble := create_pbr_material(Color(0.82, 0.80, 0.76), 0.45)

	for i in _count("Column"):
		var side := -1.0 if i % 2 == 0 else 1.0
		_place(meshes["Column"], marble, Vector3(side * 5.0, 0.0, 10.0 - 6.0 * float(i >> 1)), 0.0, 1.0)
	for mesh_name: String in ["Boulder", "RockA", "RockB"]:
		var spec: Dictionary = LAYOUT[mesh_name]
		for i in _count(mesh_name):
			var size := rng.randf_range(spec["scale"].x, spec["scale"].y)
			var z := rng.randf_range(-34.0, 9.0)
			_place(meshes[mesh_name], dark_stone if i % 3 == 0 else stone,
					Vector3(_in_view_x(z, rng), size * 0.35, z), rng.randf_range(0.0, TAU), size)
	var leaves := _leaf_material()
	for i in _count("Bush"):
		var z := rng.randf_range(2.0, 12.0)
		_place(meshes["Bush"], leaves, Vector3(_in_view_x(z, rng), 0.0, z), rng.randf_range(0.0, TAU),
				rng.randf_range(LAYOUT["Bush"]["scale"].x, LAYOUT["Bush"]["scale"].y))

	if not stress_table_out.is_empty():
		_write_table(meshes)


func _load_meshes() -> Dictionary:
	# The committed .import file outlives a missing .glb, so only the load can tell.
	var packed := load(MESHES_PATH) as PackedScene
	if packed == null:
		push_error("[Prism RP QA] %s is missing: run tools/make_meshlet_stress.py, then import the project." % MESHES_PATH)
		return {}
	var imported: Node = packed.instantiate()
	var meshes := {}
	for node: MeshInstance3D in imported.find_children("*", "MeshInstance3D", true, false):
		meshes[String(node.name)] = node.mesh
	imported.queue_free()
	for mesh_name: String in LAYOUT:
		if not meshes.has(mesh_name):
			push_error("[Prism RP QA] %s has no mesh named %s." % [MESHES_PATH, mesh_name])
			return {}
	return meshes


func _count(mesh_name: String) -> int:
	return maxi(1, roundi(LAYOUT[mesh_name]["count"] * stress_scale))


# An x inside the camera's view at depth z, with a margin, so every instance reaches Track B at the gate viewpoint.
func _in_view_x(z: float, rng: RandomNumberGenerator) -> float:
	var distance := base_camera_position.z - z
	var half_width := tan(deg_to_rad(camera_fov) * 0.5) * distance * (16.0 / 9.0) * 0.7
	return rng.randf_range(-half_width, half_width)


func _place(mesh: Mesh, material: Material, at: Vector3, yaw: float, size: float) -> void:
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.transform = Transform3D(Basis(Vector3.UP, yaw).scaled(Vector3.ONE * size), at)
	add_child(instance)


func _stone_material(tint: Color) -> StandardMaterial3D:
	var material := create_pbr_material(tint, 0.88)
	material.albedo_texture = _speckle_texture(128)
	return material


func _leaf_material() -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_texture = _leaf_texture(64)
	material.albedo_color = Color(0.30, 0.52, 0.20)
	material.roughness = 0.6
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	material.alpha_scissor_threshold = 0.5
	return material


# Grey speckles, so the stone's texture path is in use.
func _speckle_texture(size: int) -> ImageTexture:
	var rng := RandomNumberGenerator.new()
	rng.seed = 77
	var image := Image.create(size, size, false, Image.FORMAT_RGBA8)
	for y in size:
		for x in size:
			var shade := 0.75 + 0.25 * rng.randf()
			image.set_pixel(x, y, Color(shade, shade, shade))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


# A leaf shape, opaque inside and transparent outside.
func _leaf_texture(size: int) -> ImageTexture:
	var image := Image.create(size, size, false, Image.FORMAT_RGBA8)
	for y in size:
		var v := float(y) / float(size - 1)
		for x in size:
			var u := float(x) / float(size - 1) * 2.0 - 1.0
			var inside := absf(u) <= sin(v * PI) * 0.8 and v > 0.05 and v < 0.95
			image.set_pixel(x, y, Color(1.0, 1.0, 1.0, 1.0 if inside else 0.0))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


func _write_table(meshes: Dictionary) -> void:
	var table := {}
	for mesh_name: String in meshes:
		var mesh: ArrayMesh = meshes[mesh_name]
		table[str(mesh.get_rid().get_id())] = {
			"name": mesh_name,
			"triangles": int(mesh.surface_get_array_index_len(0) / 3.0),
			"instances": _count(mesh_name),
		}
	var file := FileAccess.open(stress_table_out, FileAccess.WRITE)
	if file == null:
		push_error("[Prism RP QA] Can't write %s." % stress_table_out)
		return
	file.store_string(JSON.stringify(table, "  ", true))
