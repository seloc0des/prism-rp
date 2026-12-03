extends Node
# The main scene of run_meshlet_import.sh's throwaway project. It runs in the custom editor binary, an exported
# release template and stock Godot, so it names no class the engine module or the GDExtension adds.
#
# User arguments:
#   --make-glb=<path>   write the test meshes to a .glb and quit.
#   --expect=meshlets   every triangle surface of res://meshes.glb carries Track B data (engine patch 0009), checked
#                       against the surface's own arrays; nothing else does. Then, with --scratch=<dir>, meshes made
#                       from that data are freed and added again, and the scene's meshes are saved and loaded again,
#                       and all of it has to read back unchanged.
#   --expect=none       no surface carries any (stock Godot, the import option off, or a game with Track B off).
#   --reference         also require the meshlets to match PrismMeshletBuilder's byte for byte (needs the GDExtension).
#   --malformed         instead, hand mesh storage broken copies of the data, none of which may survive.
# Prints one MESHLET_IMPORT line per surface, MESHLET_IMPORT_UPLOADS with the number of surfaces it gave the renderer,
# then MESHLET_IMPORT_TEST: PASS or FAIL.

const VERSION := 2
const HEADER_SIZE := 32
const MESHLET_STRIDE := 64
const LOD_STRIDE := 48
const POSITION_STRIDE := 16
const ATTRIBUTE_STRIDE := 48
# Frames rendered after handing the renderer data, so that with Track B active it has uploaded it and the readback
# comes from the GPU.
const SETTLE_FRAMES := 5

var _failures: PackedStringArray = []
var _uploads := 0


func _ready() -> void:
	var args := {}
	for arg in OS.get_cmdline_user_args():
		var parts := arg.trim_prefix("--").split("=", true, 1)
		args[parts[0]] = parts[1] if parts.size() > 1 else ""
	if args.has("make-glb"):
		_make_glb(args["make-glb"])
		get_tree().quit()
		return

	var scene: PackedScene = load("res://meshes.glb")
	if scene == null:
		_finish(["res://meshes.glb did not load"])
		return
	var root := scene.instantiate()
	add_child(root)
	var camera := Camera3D.new()
	camera.position = Vector3(0, 3, 9)
	add_child(camera)
	camera.look_at(Vector3.ZERO)
	await _settle()

	var expect: String = args.get("expect", "meshlets")
	var instances := root.find_children("*", "MeshInstance3D", true, false)
	if instances.is_empty():
		_failures.append("the scene has no MeshInstance3D")
	# One entry per surface with data: label, mesh, surface, data (its surface dictionary) and blob.
	var baked: Array[Dictionary] = []
	for node: MeshInstance3D in instances:
		for surface in node.mesh.get_surface_count():
			var entry := _check_surface(node, surface, expect, args.has("reference"))
			if not entry.is_empty():
				baked.append(entry)
	_uploads += baked.size()

	if _failures.is_empty() and args.has("malformed"):
		await _check_malformed(instances, baked)
	elif _failures.is_empty() and expect == "meshlets" and args.has("scratch"):
		await _exercise_pools(baked)
		await _check_resave(instances, args["scratch"])
	print("MESHLET_IMPORT_UPLOADS: %d" % _uploads)
	_finish(_failures)


func _settle() -> void:
	for i in SETTLE_FRAMES:
		await get_tree().process_frame


func _finish(failures: PackedStringArray) -> void:
	for failure in failures:
		print("FAIL: " + failure)
	print("MESHLET_IMPORT_TEST: " + ("PASS" if failures.is_empty() else "FAIL"))
	get_tree().quit(0 if failures.is_empty() else 1)


func _blob(mesh: RID, surface: int) -> PackedByteArray:
	var data: Dictionary = RenderingServer.mesh_get_surface(mesh, surface)
	return data.get("prism_track_b", PackedByteArray())


# Checks one surface and returns its entry for `baked`, or an empty Dictionary if it has no data.
func _check_surface(node: MeshInstance3D, surface: int, expect: String, reference: bool) -> Dictionary:
	var label := "%s/%d" % [node.name, surface]
	var data: Dictionary = RenderingServer.mesh_get_surface(node.mesh.get_rid(), surface)
	var blob: PackedByteArray = data.get("prism_track_b", PackedByteArray())
	var triangles: bool = node.mesh.surface_get_primitive_type(surface) == Mesh.PRIMITIVE_TRIANGLES
	if blob.is_empty():
		print("MESHLET_IMPORT: %s: none" % label)
		if expect == "meshlets" and triangles:
			_failures.append("%s is a triangle surface without Track B data" % label)
		return {}
	if expect == "none" or not triangles:
		_failures.append("%s has Track B data it shouldn't" % label)
		return {}

	var vertex_count: int = data["vertex_count"]
	var meshlet_count := blob.decode_u32(4)
	var meshlet_vertex_count := blob.decode_u32(8)
	var triangle_count := blob.decode_u32(12)
	var lod0_count := blob.decode_u32(16)
	var expected_size := HEADER_SIZE + meshlet_count * (MESHLET_STRIDE + LOD_STRIDE) \
			+ (meshlet_vertex_count + triangle_count) * 4 + vertex_count * (POSITION_STRIDE + ATTRIBUTE_STRIDE)
	if blob.decode_u32(0) != VERSION or meshlet_count == 0 or blob.size() != expected_size:
		_failures.append("%s has a malformed header or size (%d bytes, expected %d)" % [label, blob.size(), expected_size])
		return {}
	# A surface that isn't fully opaque keeps full detail only; an opaque one with a few meshlets gets coarser levels.
	var material := node.mesh.surface_get_material(surface) as BaseMaterial3D
	var opaque := material == null or material.transparency == BaseMaterial3D.TRANSPARENCY_DISABLED
	if not opaque and meshlet_count != lod0_count:
		_failures.append("%s isn't opaque but has %d coarser meshlets" % [label, meshlet_count - lod0_count])
	if opaque and lod0_count >= 4 and meshlet_count <= lod0_count:
		_failures.append("%s has %d meshlets and no coarser level" % [label, lod0_count])

	var hashing := HashingContext.new()
	hashing.start(HashingContext.HASH_SHA256)
	hashing.update(blob)
	print("MESHLET_IMPORT: %s: %d meshlets, %d meshlet vertices, %d triangles, sha256 %s"
			% [label, meshlet_count, meshlet_vertex_count, triangle_count, hashing.finish().hex_encode()])

	var lods_at := HEADER_SIZE + meshlet_count * MESHLET_STRIDE
	var vertices_at := lods_at + meshlet_count * LOD_STRIDE
	var triangles_at := vertices_at + meshlet_vertex_count * 4
	var positions_at := triangles_at + triangle_count * 4
	var attributes_at := positions_at + vertex_count * POSITION_STRIDE
	var mismatch := _vertex_mismatch(blob, positions_at, attributes_at, node.mesh.surface_get_arrays(surface))
	if not mismatch.is_empty():
		_failures.append("%s %s" % [label, mismatch])

	if reference:
		if not ClassDB.class_exists("PrismMeshletBuilder"):
			_failures.append("--reference needs the GDExtension, and PrismMeshletBuilder isn't loaded")
		else:
			var built: Object = ClassDB.class_call_static("PrismMeshletBuilder", "build_surface", node.mesh, surface)
			if built.get_lod0_meshlet_count() != lod0_count:
				_failures.append("%s: %d full-detail meshlets, PrismMeshletBuilder has %d" % [label, lod0_count, built.get_lod0_meshlet_count()])
			var sections := {
				"meshlets": [blob.slice(HEADER_SIZE, lods_at), built.get_meshlets()],
				"meshlet LODs": [blob.slice(lods_at, vertices_at), built.get_lods()],
				"meshlet vertices": [blob.slice(vertices_at, triangles_at), built.get_vertices().to_byte_array()],
				"triangles": [blob.slice(triangles_at, positions_at), built.get_triangles().to_byte_array()],
			}
			for section: String in sections:
				if sections[section][0] != sections[section][1]:
					_failures.append("%s: the %s differ from PrismMeshletBuilder's" % [label, section])

	return {"label": label, "mesh": node.mesh, "surface": surface, "data": data, "blob": blob,
			"lods_at": lods_at, "vertices_at": vertices_at, "triangles_at": triangles_at}


# The vertex sections against the surface's arrays, with the import plugin's stand-ins for missing streams: an up
# normal, an X tangent, zero UVs. Returns what differs first, or an empty string.
func _vertex_mismatch(blob: PackedByteArray, positions_at: int, attributes_at: int, arrays: Array) -> String:
	var positions: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var normals: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
	var tangents: PackedFloat32Array = arrays[Mesh.ARRAY_TANGENT] if arrays[Mesh.ARRAY_TANGENT] != null else PackedFloat32Array()
	var uvs: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV] if arrays[Mesh.ARRAY_TEX_UV] != null else PackedVector2Array()
	var uv2s: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV2] if arrays[Mesh.ARRAY_TEX_UV2] != null else PackedVector2Array()
	var count := positions.size()
	for i in count:
		var at := positions_at + i * POSITION_STRIDE
		var expected := [positions[i].x, positions[i].y, positions[i].z, 1.0]
		if _floats(blob, at, 4) != expected:
			return "vertex %d: position %s, the surface has %s" % [i, _floats(blob, at, 4), expected]
		at = attributes_at + i * ATTRIBUTE_STRIDE
		var n := normals[i] if normals.size() == count else Vector3(0, 1, 0)
		var uv := uvs[i] if uvs.size() == count else Vector2()
		var uv2 := uv2s[i] if uv2s.size() == count else Vector2()
		expected = [n.x, n.y, n.z, 0.0]
		expected.append_array(Array(tangents.slice(4 * i, 4 * i + 4)) if tangents.size() == 4 * count else [1.0, 0.0, 0.0, 1.0])
		expected.append_array([uv.x, uv.y, uv2.x, uv2.y])
		if _floats(blob, at, 12) != expected:
			return "vertex %d: attributes %s, the surface has %s" % [i, _floats(blob, at, 12), expected]
	return ""


func _floats(blob: PackedByteArray, at: int, count: int) -> Array:
	var out := []
	for i in count:
		out.append(blob.decode_float(at + 4 * i))
	return out


# Meshes made straight from the baked surfaces get ranges of their own in mesh storage's scene-wide buffers. Freeing
# three neighbours merges their ranges, and the next two meshes reuse the space. Every mesh still alive, the scene's
# included, has to read back what it was given.
func _exercise_pools(baked: Array[Dictionary]) -> void:
	if baked.size() < 4:
		_failures.append("the pool exercise needs 4 baked surfaces, the scene has %d" % baked.size())
		return
	var made: Array[RID] = []
	for entry in baked:
		made.append(RenderingServer.mesh_create_from_surfaces([entry["data"]]))
	_uploads += made.size()
	await _settle()
	var live := {made[3]: baked[3]["blob"]}
	for i in range(4, made.size()):
		live[made[i]] = baked[i]["blob"]
	for i in [0, 2, 1]:
		RenderingServer.free_rid(made[i])
	for i in [1, 3]:
		live[RenderingServer.mesh_create_from_surfaces([baked[i]["data"]])] = baked[i]["blob"]
		_uploads += 1
	await _settle()
	for mesh: RID in live:
		if _blob(mesh, 0) != live[mesh]:
			_failures.append("a mesh made from the baked data read back different data after the pools were reused")
	for entry in baked:
		if _blob(entry["mesh"].get_rid(), entry["surface"]) != entry["blob"]:
			_failures.append("%s read back different data after the pools were reused" % entry["label"])
	for mesh: RID in live:
		RenderingServer.free_rid(mesh)


# Saving reads the data back through the renderer; a copy loaded from that file has to carry the same data.
func _check_resave(instances: Array[Node], scratch: String) -> void:
	var copies := {}
	for node: MeshInstance3D in instances:
		var path := scratch.path_join("%s.res" % node.name)
		var err := ResourceSaver.save(node.mesh, path)
		if err != OK:
			_failures.append("saving %s failed: %s" % [node.name, error_string(err)])
			continue
		var copy: Mesh = ResourceLoader.load(path, "", ResourceLoader.CACHE_MODE_IGNORE)
		copies[node] = copy
		for surface in copy.get_surface_count():
			if not _blob(copy.get_rid(), surface).is_empty():
				_uploads += 1
	await _settle()
	for node: MeshInstance3D in copies:
		for surface in node.mesh.get_surface_count():
			if _blob(copies[node].get_rid(), surface) != _blob(node.mesh.get_rid(), surface):
				_failures.append("%s/%d changed when saved and loaded again" % [node.name, surface])


# Hands mesh storage broken copies of the Sphere's data, and the Sphere's data on a line surface. Each has to be
# dropped (the run script counts the errors), and the surface kept without it. Each case prints the reason mesh storage
# has to give, so the run script can tell a case caught by the check meant for it from one an earlier check caught.
func _check_malformed(instances: Array[Node], baked: Array[Dictionary]) -> void:
	var source: Dictionary = baked[0]
	var blob: PackedByteArray = source["blob"]
	var meshlet_count := blob.decode_u32(4)
	var lod0_count := blob.decode_u32(16)
	if meshlet_count <= lod0_count:
		_failures.append("the broken-data check needs a surface with coarser meshlets")
		return
	var lods_at: int = source["lods_at"]
	var first_coarse_at := lods_at + lod0_count * LOD_STRIDE
	var cases := {}  # what's broken: [data, the reason mesh storage gives]

	var broken := blob.duplicate()
	broken.encode_u32(0, VERSION + 1)
	cases["an unknown version"] = [broken, "its version is unknown"]
	broken = blob.duplicate()
	broken.encode_u32(0, 1)
	cases["the version before cluster LOD"] = [broken, "its version is unknown"]
	broken = blob.duplicate()
	broken.encode_u32(16, 0)
	cases["no full-detail meshlets"] = [broken, "its full-detail meshlet count is out of range"]
	broken = blob.duplicate()
	broken.encode_u32(16, meshlet_count + 1)
	cases["more full-detail meshlets than meshlets"] = [broken, "its full-detail meshlet count is out of range"]
	cases["a short size"] = [blob.slice(0, blob.size() - 4), "its size doesn't match its header"]
	broken = blob.duplicate()
	broken.encode_u32(HEADER_SIZE + 8, 65)
	cases["a meshlet over the mesh shader's vertex limit"] = [broken, "a meshlet is outside the mesh shader's limits"]
	broken = blob.duplicate()
	broken.encode_u32(HEADER_SIZE + 4, blob.decode_u32(12))
	cases["a meshlet past the triangles"] = [broken, "a meshlet points past the meshlet vertices or triangles"]
	broken = blob.duplicate()
	broken.encode_u32(source["triangles_at"], 0xFFFFFF)
	cases["a triangle past its meshlet's vertices"] = [broken, "a triangle points past its meshlet's vertices"]
	broken = blob.duplicate()
	broken.encode_u32(source["vertices_at"], source["data"]["vertex_count"])
	cases["a meshlet vertex past the surface's vertices"] = [broken, "a meshlet vertex points past the surface's vertices"]
	broken = blob.duplicate()
	broken.encode_float(lods_at, NAN)
	cases["a NaN in a meshlet's LOD bounds"] = [broken, "a meshlet's LOD bounds aren't finite"]
	broken = blob.duplicate()
	broken.encode_float(lods_at + 16, INF)
	cases["an infinite parent centre"] = [broken, "a meshlet's LOD bounds aren't finite"]
	broken = blob.duplicate()
	broken.encode_float(lods_at + 12, -1.0)
	cases["a negative radius"] = [broken, "a meshlet's LOD bounds are negative or its parent's error is under its own"]
	broken = blob.duplicate()
	broken.encode_float(first_coarse_at + 32, 1.0)
	broken.encode_float(first_coarse_at + 36, 0.5)
	cases["a parent error under the meshlet's own"] = [broken, "a meshlet's LOD bounds are negative or its parent's error is under its own"]
	broken = blob.duplicate()
	broken.encode_u32(lods_at + 40, 1)
	cases["a full-detail meshlet with a depth"] = [broken, "the meshlets aren't ordered full detail first, then by depth"]
	broken = blob.duplicate()
	broken.encode_u32(first_coarse_at + 40, 0)
	cases["a coarser meshlet at depth 0"] = [broken, "the meshlets aren't ordered full detail first, then by depth"]
	broken = blob.duplicate()
	broken.encode_u32(first_coarse_at + 40, 99)
	cases["depths out of order"] = [broken, "the meshlets aren't ordered full detail first, then by depth"]

	var made := {}
	for reason: String in cases:
		var data: Dictionary = source["data"].duplicate()
		data["prism_track_b"] = cases[reason][0]
		made[reason] = RenderingServer.mesh_create_from_surfaces([data])
		print("MESHLET_IMPORT_EXPECT: %s" % cases[reason][1])
	for node: MeshInstance3D in instances:
		for surface in node.mesh.get_surface_count():
			if node.mesh.surface_get_primitive_type(surface) != Mesh.PRIMITIVE_TRIANGLES:
				var data: Dictionary = RenderingServer.mesh_get_surface(node.mesh.get_rid(), surface)
				data["prism_track_b"] = blob
				made["data on a line surface"] = RenderingServer.mesh_create_from_surfaces([data])
				print("MESHLET_IMPORT_EXPECT: the surface isn't made of triangles")
	await _settle()
	for reason: String in made:
		if not _blob(made[reason], 0).is_empty():
			_failures.append("mesh storage kept data with %s" % reason)
		RenderingServer.free_rid(made[reason])
	print("MESHLET_IMPORT_MALFORMED: %d" % made.size())


# A sphere, a torus and a subdivided plane give one, a few and many meshlets per surface. "Mixed" pairs a triangle
# surface with a line surface, which has to stay without Track B data.
func _make_glb(path: String) -> void:
	var root := Node3D.new()
	root.name = "Meshes"
	var sphere := SphereMesh.new()
	sphere.radial_segments = 48
	sphere.rings = 24
	var torus := TorusMesh.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(6, 6)
	plane.subdivide_width = 40
	plane.subdivide_depth = 40
	# Alpha-scissor cards: their surface has to keep full detail only.
	var leaves := PlaneMesh.new()
	leaves.size = Vector2(4, 4)
	leaves.subdivide_width = 30
	leaves.subdivide_depth = 30
	var leaf_material := StandardMaterial3D.new()
	leaf_material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	leaves.material = leaf_material
	var meshes := {"Sphere": sphere, "Torus": torus, "Grid": plane, "Leaves": leaves, "Mixed": _mixed_mesh()}
	var x := -4.5
	for mesh_name: String in meshes:
		var instance := MeshInstance3D.new()
		instance.name = mesh_name
		instance.mesh = meshes[mesh_name]
		instance.position.x = x
		x += 3.0
		root.add_child(instance)
		instance.owner = root

	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var err := document.append_from_scene(root, state)
	if err == OK:
		err = document.write_to_filesystem(state, path)
	root.free()
	print("MESHLET_IMPORT: wrote %s (%s)" % [path, error_string(err)])


func _mixed_mesh() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, BoxMesh.new().get_mesh_arrays())
	var lines := []
	lines.resize(Mesh.ARRAY_MAX)
	lines[Mesh.ARRAY_VERTEX] = PackedVector3Array([Vector3(-1, 0, 0), Vector3(1, 0, 0), Vector3(0, -1, 0), Vector3(0, 1, 0)])
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_LINES, lines)
	return mesh
