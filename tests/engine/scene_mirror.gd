extends SceneTree
# Checks Lumina's scene mirror (LuminaSceneMirror) on the custom engine build. Run through
# tests/engine/run_scene_mirror.sh, from the repository root with the addon linked into project/ and imported.
#
# Lumina's "Ray-Traced Albedo" debug view traces one camera ray per pixel through the mirror and writes the albedo
# it hits, so it must match Godot's own unshaded view of the same scene pixel for pixel. That covers what the mirror
# holds (meshes, MultiMesh instances and their colours, skinned and blend-shape meshes in their current pose,
# transforms, UVs, textures, colours, materials and their overrides, culling, alpha scissor) and what it leaves out
# (hidden and shadow-only meshes). Meshes with gi_mode disabled are left out of the mirror on purpose: where the
# unshaded view draws one, the ray-traced view keeps Godot's lit pixel instead of writing its albedo.
#
# Phase A captures both views of the scene as built, its two skinned columns (one mesh, a skeleton each) and its
# blend-shape panel already out of their rest pose. Phase B moves and resizes the box, frees the sphere, adds a
# cylinder and a dense sphere big enough to make the mirror grow its buffers while the other meshes are live, moves,
# recolours and hides MultiMesh instances, and poses the columns and the panel again (moving one column), then
# captures both again: the mirror has to follow the scene tree. Phase C changes nothing but MultiMesh instances, so
# only the instances' own change can make the mirror rebuild its TLAS. Phase D leaves the effect off long enough for
# the mirror to release everything, turns it back on and compares with phase C's unshaded capture: the mirror has to
# start again from nothing, poses included. Phase E changes nothing but the poses and the blend shape weight, so only
# Godot's skinning pass can make the mirror rebuild. They swing to their new values a step a frame first, which makes
# Godot (with Lumina's motion vectors on) alternate between its two deformed buffers for each instance.

const SIZE := Vector2i(640, 360)
const SETTLE_FRAMES := 8
const TOLERANCE := 6            # per 8-bit channel
const MAX_MISMATCH := 0.0003    # share of compared pixels allowed to differ (silhouette rounding), about 69
const SPOT_TOLERANCE := 4
const IDLE_FRAMES := 150        # more than LuminaSceneMirror::kIdleFramesBeforeRelease (120)

const BONE_LENGTH := 0.5
const POSE_CHANGE_PIXELS := 300   # phase E's poses must move at least this many pixels of the unshaded view
const POSE_SWING_FRAMES := 6

enum Step {
	SETTLE_RT_A, SETTLE_UNSHADED_A, SETTLE_RT_B, SETTLE_UNSHADED_B, SETTLE_RT_C, SETTLE_UNSHADED_C, IDLE, SETTLE_RT_D,
	SETTLE_RT_E, SETTLE_UNSHADED_E,
}

var failures := 0
var step := Step.SETTLE_RT_A
var frames := 0
var effect: CompositorEffect
var camera: Camera3D
var box: MeshInstance3D
var sphere: MeshInstance3D
var gi_disabled: MeshInstance3D
var multimesh: MultiMesh
var skeletons: Array[Skeleton3D] = []
var morph: MeshInstance3D
var sphere_pixel: Vector2i
var ray_traced: Image
var unshaded_latest: Image


func _initialize() -> void:
	root.size = SIZE
	effect = ClassDB.instantiate("LuminaCascadesCompositorEffect") as CompositorEffect
	if effect == null:
		_fail("LuminaCascadesCompositorEffect is missing: is the Prism RP extension loaded?")
		quit(1)
		return
	effect.set("debug_view_mode", 8)
	_build_scene()


func _process(_delta: float) -> bool:
	if effect == null:
		return true
	frames += 1
	if step == Step.SETTLE_RT_A and frames >= SETTLE_FRAMES:
		ray_traced = _capture()
		_show_unshaded(true)
		_next(Step.SETTLE_UNSHADED_A)
	elif step == Step.SETTLE_UNSHADED_A and frames >= SETTLE_FRAMES:
		_compare("A", ray_traced, _capture())
		sphere_pixel = Vector2i(camera.unproject_position(sphere.global_position))
		_change_scene()
		_show_unshaded(false)
		_next(Step.SETTLE_RT_B)
	elif step == Step.SETTLE_RT_B and frames >= SETTLE_FRAMES:
		ray_traced = _capture()
		_show_unshaded(true)
		_next(Step.SETTLE_UNSHADED_B)
	elif step == Step.SETTLE_UNSHADED_B and frames >= SETTLE_FRAMES:
		_compare("B", ray_traced, _capture())
		_change_multimesh_only()
		_show_unshaded(false)
		_next(Step.SETTLE_RT_C)
	elif step == Step.SETTLE_RT_C and frames >= SETTLE_FRAMES:
		ray_traced = _capture()
		_show_unshaded(true)
		_next(Step.SETTLE_UNSHADED_C)
	elif step == Step.SETTLE_UNSHADED_C and frames >= SETTLE_FRAMES:
		unshaded_latest = _capture()
		_compare("C", ray_traced, unshaded_latest)
		_next(Step.IDLE)
	elif step == Step.IDLE and frames >= IDLE_FRAMES:
		_show_unshaded(false)
		_next(Step.SETTLE_RT_D)
	elif step == Step.SETTLE_RT_D and frames >= SETTLE_FRAMES:
		_compare("D", _capture(), unshaded_latest)
		_next(Step.SETTLE_RT_E)
	elif step == Step.SETTLE_RT_E and frames <= POSE_SWING_FRAMES:
		_swing_poses(frames)
	elif step == Step.SETTLE_RT_E and frames >= POSE_SWING_FRAMES + SETTLE_FRAMES:
		ray_traced = _capture()
		_show_unshaded(true)
		_next(Step.SETTLE_UNSHADED_E)
	elif step == Step.SETTLE_UNSHADED_E and frames >= SETTLE_FRAMES:
		var unshaded := _capture()
		_compare("E", ray_traced, unshaded)
		var moved := _differing_pixels(unshaded, unshaded_latest)
		_check(moved >= POSE_CHANGE_PIXELS, "phase E: the new poses change the unshaded view (%d pixels)" % moved)
		print("SCENE_MIRROR_TEST: ", "PASS" if failures == 0 else "FAIL")
		quit(0 if failures == 0 else 1)
	return false


func _next(next_step: Step) -> void:
	step = next_step
	frames = 0


func _show_unshaded(unshaded: bool) -> void:
	effect.enabled = not unshaded
	root.debug_draw = Viewport.DEBUG_DRAW_UNSHADED if unshaded else Viewport.DEBUG_DRAW_DISABLED


func _capture() -> Image:
	var image := root.get_texture().get_image()
	image.convert(Image.FORMAT_RGB8)
	return image


func _build_scene() -> void:
	var environment := Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color.BLACK
	environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	var compositor := Compositor.new()
	compositor.compositor_effects = [effect]
	var world_environment := WorldEnvironment.new()
	world_environment.environment = environment
	world_environment.compositor = compositor
	root.add_child(world_environment)

	# Lit, the frame differs from the unshaded one, so a debug view that never ran can't pass.
	var sun := DirectionalLight3D.new()
	sun.light_energy = 0.3
	sun.rotation_degrees = Vector3(-50.0, 30.0, 0.0)
	root.add_child(sun)

	camera = Camera3D.new()
	root.add_child(camera)
	camera.look_at_from_position(Vector3(0.0, 4.0, 7.0), Vector3(0.0, 0.8, 0.0))

	var floor_material := StandardMaterial3D.new()
	floor_material.albedo_texture = _checker_texture()
	floor_material.uv1_scale = Vector3(2.0, 2.0, 1.0)
	var plane := PlaneMesh.new()
	plane.size = Vector2(8.0, 8.0)
	_add_mesh(plane, Vector3.ZERO, floor_material)

	box = _add_mesh(BoxMesh.new(), Vector3(-2.0, 0.6, 0.0), _color_material(Color(0.8, 0.3, 0.1)))
	box.rotation_degrees.y = 30.0
	box.scale = Vector3(1.0, 1.2, 1.0)

	sphere = _add_mesh(SphereMesh.new(), Vector3(2.0, 0.8, 0.0), null)
	sphere.material_override = _color_material(Color(0.2, 0.7, 0.3))

	var two_surfaces := _add_mesh(_two_surface_mesh(), Vector3(0.0, 1.6, -2.0), null)
	two_surfaces.set_surface_override_material(1, _color_material(Color(0.15, 0.25, 0.9)))

	# Quads face +Z, toward the camera; turned around, only the double-sided one shows its back.
	var one_sided := _add_mesh(QuadMesh.new(), Vector3(-1.2, 2.6, 1.0), _color_material(Color(0.9, 0.9, 0.1)))
	one_sided.rotation_degrees.y = 180.0
	var two_sided_material := _color_material(Color(0.8, 0.1, 0.7))
	two_sided_material.cull_mode = BaseMaterial3D.CULL_DISABLED
	var two_sided := _add_mesh(QuadMesh.new(), Vector3(1.2, 2.6, 1.0), two_sided_material)
	two_sided.rotation_degrees.y = 180.0

	var cutout_material := _color_material(Color(1.0, 0.55, 0.1))
	cutout_material.albedo_texture = _stripe_alpha_texture()
	cutout_material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	cutout_material.alpha_scissor_threshold = 0.5
	_add_mesh(QuadMesh.new(), Vector3(0.0, 2.6, 1.0), cutout_material)

	var hidden := _add_mesh(BoxMesh.new(), Vector3(0.0, 0.4, 1.5), _color_material(Color.WHITE))
	hidden.visible = false
	var shadow_only := _add_mesh(BoxMesh.new(), Vector3(-0.8, 0.4, 2.0), _color_material(Color.WHITE))
	shadow_only.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY

	gi_disabled = _add_mesh(BoxMesh.new(), Vector3(3.0, 2.4, -1.5), _color_material(Color(0.9, 0.9, 0.9)))
	gi_disabled.scale = Vector3(0.6, 0.6, 0.6)
	gi_disabled.gi_mode = GeometryInstance3D.GI_MODE_DISABLED

	# Three boxes in a MultiMesh, coloured per instance through a material that takes the vertex colour as albedo.
	# The buffer is set in one go, as a MultiMesh loaded from a scene file has it. A second node draws the same
	# MultiMesh with an override material that ignores vertex colour, so the instance colours must not show there.
	var instance_box := BoxMesh.new()
	instance_box.size = Vector3(0.4, 0.4, 0.4)
	var tinted := _color_material(Color.WHITE)
	tinted.vertex_color_use_as_albedo = true
	instance_box.material = tinted
	multimesh = MultiMesh.new()
	multimesh.transform_format = MultiMesh.TRANSFORM_3D
	multimesh.use_colors = true
	multimesh.use_custom_data = true   # read by no material here; it widens each instance's record in the buffer
	multimesh.mesh = instance_box
	multimesh.instance_count = 3
	var stretched := Basis(Vector3.UP, deg_to_rad(30.0)).scaled(Vector3(1.0, 1.5, 1.0))
	multimesh.buffer = _multimesh_buffer(
			[Transform3D(stretched, Vector3(-0.9, 0.3, 0.0)), Transform3D(Basis(), Vector3(0.0, 0.2, 0.0)),
					Transform3D(Basis(), Vector3(0.9, 0.2, 0.0))],
			[Color(0.9, 0.2, 0.2), Color(0.2, 0.9, 0.3), Color(0.95, 0.85, 0.1)])
	var tinted_boxes := MultiMeshInstance3D.new()
	tinted_boxes.multimesh = multimesh
	tinted_boxes.position = Vector3(-0.2, 0.0, 2.8)
	tinted_boxes.rotation_degrees.y = 15.0
	root.add_child(tinted_boxes)
	var plain_boxes := MultiMeshInstance3D.new()
	plain_boxes.multimesh = multimesh
	plain_boxes.material_override = _color_material(Color(0.3, 0.3, 0.8))
	plain_boxes.position = Vector3(2.2, 0.0, 3.2)
	root.add_child(plain_boxes)

	# Two columns skinned to one mesh, each with a skeleton of its own, one textured through the mesh's material and
	# one through an override, and a vertex-coloured panel with a blend shape. They start posed, so phase A already
	# needs each instance's deformed copy.
	var column := _skinned_column_mesh()
	var column_material := StandardMaterial3D.new()
	column_material.albedo_texture = _band_texture()
	column.surface_set_material(0, column_material)
	skeletons.push_back(_add_skinned(column, Vector3(0.7, 0.0, 0.4), null))
	skeletons.push_back(_add_skinned(column, Vector3(-0.6, 0.0, 0.1), _color_material(Color(0.25, 0.8, 0.75))))
	_pose(skeletons[0], 35.0, -25.0)
	_pose(skeletons[1], -30.0, 40.0)
	morph = _add_mesh(_morph_panel_mesh(), Vector3(1.4, 0.1, -0.9), null)
	morph.set_blend_shape_value(0, 0.6)


func _change_scene() -> void:
	box.position = Vector3(-1.5, 0.6, 1.0)
	(box.mesh as BoxMesh).size = Vector3(1.4, 1.0, 1.0)   # its "changed" signal: the mirror reads it again
	sphere.queue_free()
	var cylinder := CylinderMesh.new()
	cylinder.top_radius = 0.4
	cylinder.bottom_radius = 0.6
	_add_mesh(cylinder, Vector3(2.4, 1.0, 1.8), _color_material(Color(0.9, 0.85, 0.2)))
	# About 197k triangle corners, ten times what the mirror's first buffers hold.
	var dense := SphereMesh.new()
	dense.radial_segments = 256
	dense.rings = 128
	_add_mesh(dense, Vector3(-2.8, 0.5, -1.5), _color_material(Color(0.6, 0.4, 0.8)))
	# The mirror reads the MultiMesh every frame: a moved instance, a new colour, and the last instance not drawn.
	multimesh.set_instance_transform(0, Transform3D(Basis(), Vector3(-0.9, 0.2, 0.5)))
	multimesh.set_instance_color(1, Color(0.1, 0.7, 0.9))
	multimesh.visible_instance_count = 2
	# New poses, and a column moved as a whole.
	_pose(skeletons[0], -20.0, 45.0)
	_pose(skeletons[1], 50.0, -15.0)
	skeletons[1].position = Vector3(-0.4, 0.0, 0.5)
	morph.set_blend_shape_value(0, 1.0)


# Only MultiMesh instances change: no mesh is added or freed, so the instances alone have to make the mirror rebuild.
func _change_multimesh_only() -> void:
	multimesh.set_instance_transform(2, Transform3D(Basis(Vector3.UP, deg_to_rad(45.0)), Vector3(1.0, 0.2, 0.6)))
	multimesh.set_instance_color(0, Color(0.95, 0.5, 0.1))
	multimesh.visible_instance_count = 3


# Only the poses and the blend shape weight change, from phase B's values to phase E's, a step each frame until the
# last of POSE_SWING_FRAMES, which holds.
func _swing_poses(frame: int) -> void:
	var t := float(frame) / POSE_SWING_FRAMES
	_pose(skeletons[0], lerpf(-20.0, 10.0, t), lerpf(45.0, -40.0, t))
	_pose(skeletons[1], lerpf(50.0, -45.0, t), lerpf(-15.0, 20.0, t))
	morph.set_blend_shape_value(0, lerpf(1.0, 0.25, t))


func _add_mesh(mesh: Mesh, position: Vector3, material: Material) -> MeshInstance3D:
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.position = position
	if material != null:
		instance.set_surface_override_material(0, material)
	root.add_child(instance)
	return instance


# A skeleton of three bones in a chain, BONE_LENGTH apart, drawing mesh through a MeshInstance3D child.
func _add_skinned(mesh: ArrayMesh, position: Vector3, material: Material) -> Skeleton3D:
	var skeleton := Skeleton3D.new()
	for bone in 3:
		skeleton.add_bone("bone_%d" % bone)
		if bone > 0:
			skeleton.set_bone_parent(bone, bone - 1)
			skeleton.set_bone_rest(bone, Transform3D(Basis(), Vector3(0.0, BONE_LENGTH, 0.0)))
	skeleton.reset_bone_poses()
	skeleton.position = position
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	instance.skeleton = NodePath("..")   # empty for a MeshInstance3D made in code; the skin comes from the rest pose
	skeleton.add_child(instance)
	root.add_child(skeleton)
	return skeleton


# Bends the middle bone about Z and the top one about X, in degrees.
func _pose(skeleton: Skeleton3D, middle_degrees: float, top_degrees: float) -> void:
	skeleton.set_bone_pose_rotation(1, Quaternion(Vector3.BACK, deg_to_rad(middle_degrees)))
	skeleton.set_bone_pose_rotation(2, Quaternion(Vector3.RIGHT, deg_to_rad(top_degrees)))


func _color_material(color: Color) -> StandardMaterial3D:
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	return material


# Godot's MultiMesh buffer for 3D transforms with colours and custom data: each row of the basis followed by that
# component of the origin, then the colour, then the custom data.
func _multimesh_buffer(transforms: Array[Transform3D], colors: Array[Color]) -> PackedFloat32Array:
	var buffer := PackedFloat32Array()
	for i in transforms.size():
		var t := transforms[i]
		for row in 3:
			buffer.append_array([t.basis.x[row], t.basis.y[row], t.basis.z[row], t.origin[row]])
		buffer.append_array([colors[i].r, colors[i].g, colors[i].b, colors[i].a])
		buffer.append_array([0.25, 0.5, 0.75, 1.0])
	return buffer


# Two side-by-side quads, one surface each. The left one has vertex colours and a material that uses them.
func _two_surface_mesh() -> ArrayMesh:
	var mesh := ArrayMesh.new()
	var colors: Array[Color] = [Color(1.0, 0.2, 0.2), Color(0.2, 1.0, 0.2), Color(0.2, 0.2, 1.0), Color(1.0, 1.0, 0.2)]
	for side in 2:
		var tool := SurfaceTool.new()
		tool.begin(Mesh.PRIMITIVE_TRIANGLES)
		var x0 := -1.0 + side * 1.05
		var corners: Array[Vector3] = [Vector3(x0, -0.5, 0.0), Vector3(x0 + 0.95, -0.5, 0.0), Vector3(x0 + 0.95, 0.5, 0.0), Vector3(x0, 0.5, 0.0)]
		# Clockwise seen from +Z, Godot's front-face winding.
		for corner in [0, 3, 2, 0, 2, 1]:
			tool.set_normal(Vector3.BACK)
			tool.set_color(colors[corner])
			tool.add_vertex(corners[corner])
		tool.commit(mesh)
	var vertex_colored := StandardMaterial3D.new()
	vertex_colored.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, vertex_colored)
	return mesh


# A square tube three bones tall with a cap on top. Each ring of vertices follows the bone it sits on; a ring at a
# joint is shared half and half with the bone above.
func _skinned_column_mesh() -> ArrayMesh:
	var vertices := PackedVector3Array()
	var normals := PackedVector3Array()
	var uvs := PackedVector2Array()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	var indices := PackedInt32Array()
	var half := 0.15
	var height := BONE_LENGTH * 3.0
	var rings := 7
	for normal: Vector3 in [Vector3.BACK, Vector3.RIGHT, Vector3.FORWARD, Vector3.LEFT]:
		var right := Vector3.UP.cross(normal)   # seen from outside
		var first := vertices.size()
		for ring in rings:
			var y := height * ring / (rings - 1)
			for side in 2:
				vertices.push_back(normal * half + right * (half if side == 1 else -half) + Vector3(0.0, y, 0.0))
				normals.push_back(normal)
				uvs.push_back(Vector2(side, y / height))
				_append_skin(bones, weights, y)
		for ring in rings - 1:
			var corner := first + ring * 2   # bottom left; +1 bottom right, +2 top left, +3 top right
			indices.append_array([corner, corner + 2, corner + 3, corner, corner + 3, corner + 1])
	# The cap, seen from above with -Z up and +X right.
	var cap := vertices.size()
	for corner: Vector2 in [Vector2(-1.0, 1.0), Vector2(1.0, 1.0), Vector2(-1.0, -1.0), Vector2(1.0, -1.0)]:
		vertices.push_back(Vector3(corner.x * half, height, corner.y * half))
		normals.push_back(Vector3.UP)
		uvs.push_back((corner + Vector2.ONE) * 0.5)
		_append_skin(bones, weights, height)
	indices.append_array([cap, cap + 2, cap + 3, cap, cap + 3, cap + 1])

	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return mesh


func _append_skin(bones: PackedInt32Array, weights: PackedFloat32Array, y: float) -> void:
	var along := y / BONE_LENGTH
	var bone := mini(floori(along), 2)
	if bone > 0 and is_equal_approx(along, float(bone)):
		bones.append_array([bone - 1, bone, 0, 0])
		weights.append_array([0.5, 0.5, 0.0, 0.0])
	else:
		bones.append_array([bone, 0, 0, 0])
		weights.append_array([1.0, 0.0, 0.0, 0.0])


# A panel facing the camera, coloured per vertex, with one blend shape that bulges its middle toward the camera and
# leans its top to the right.
func _morph_panel_mesh() -> ArrayMesh:
	var vertices := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var pushed := PackedVector3Array()
	var indices := PackedInt32Array()
	var n := 5
	for row in n:
		for column in n:
			var u := float(column) / (n - 1)
			var v := float(row) / (n - 1)
			var point := Vector3(u - 0.5, v * 0.8, 0.0)
			vertices.push_back(point)
			normals.push_back(Vector3.BACK)
			colors.push_back(Color(u, 0.3 + 0.5 * v, 1.0 - u))
			pushed.push_back(point + Vector3(0.25 * v, 0.0, 0.35 * sin(u * PI) * sin(v * PI)))
	for row in n - 1:
		for column in n - 1:
			var corner := row * n + column   # bottom left; clockwise seen from +Z
			indices.append_array([corner, corner + n, corner + n + 1, corner, corner + n + 1, corner + 1])

	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = indices
	var shape: Array = []
	shape.resize(Mesh.ARRAY_MAX)
	shape[Mesh.ARRAY_VERTEX] = pushed
	shape[Mesh.ARRAY_NORMAL] = normals
	var mesh := ArrayMesh.new()
	mesh.blend_shape_mode = Mesh.BLEND_SHAPE_MODE_NORMALIZED   # the shape holds positions, not offsets
	mesh.add_blend_shape("push")
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [shape])
	var vertex_colored := StandardMaterial3D.new()
	vertex_colored.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, vertex_colored)
	return mesh


func _checker_texture() -> ImageTexture:
	var image := Image.create_empty(8, 8, false, Image.FORMAT_RGBA8)
	for y in 8:
		for x in 8:
			image.set_pixel(x, y, Color8(200, 60, 40) if (x + y) % 2 == 0 else Color8(40, 120, 220))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


# Four bands up the texture, alternately yellow and green, each one texel tall and the same colour across, without
# mipmaps. Along a row it reads the same however a view filters it, so on the columns' grazing sides the ray-traced
# and the rasterized view agree, and the bands still show the copied UVs.
func _band_texture() -> ImageTexture:
	var image := Image.create_empty(2, 4, false, Image.FORMAT_RGBA8)
	for y in 4:
		for x in 2:
			image.set_pixel(x, y, Color8(240, 210, 50) if y % 2 == 0 else Color8(40, 130, 60))
	return ImageTexture.create_from_image(image)


# Vertical stripes two texels wide, alternately opaque and clear.
func _stripe_alpha_texture() -> ImageTexture:
	var image := Image.create_empty(8, 8, false, Image.FORMAT_RGBA8)
	for y in 8:
		for x in 8:
			image.set_pixel(x, y, Color(1.0, 1.0, 1.0, 1.0 if ((x >> 1) & 1) == 0 else 0.0))
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


func _compare(phase: String, traced: Image, unshaded: Image) -> void:
	var exclude := _screen_rect(gi_disabled)
	var compared := 0
	var mismatched := 0
	var first_bad: Array[String] = []
	for y in traced.get_height():
		for x in traced.get_width():
			if exclude.has_point(Vector2i(x, y)):
				continue
			compared += 1
			var a := traced.get_pixel(x, y)
			var b := unshaded.get_pixel(x, y)
			var diff := maxf(maxf(absf(a.r - b.r), absf(a.g - b.g)), absf(a.b - b.b)) * 255.0
			if diff > TOLERANCE:
				mismatched += 1
				if first_bad.size() < 8:
					first_bad.push_back("(%d, %d) traced %s, unshaded %s" % [x, y, a.to_html(false), b.to_html(false)])
	var share := float(mismatched) / float(maxi(compared, 1))
	_check(share <= MAX_MISMATCH, "phase %s: the ray-traced albedo matches Godot's unshaded view (%d of %d pixels differ)" % [phase, mismatched, compared])
	for line in first_bad:
		printerr("  ", line)

	var box_pixel := Vector2i(camera.unproject_position(box.global_position))
	_check_color("phase %s: the box shows its sRGB albedo" % phase, traced, box_pixel, Color(0.8, 0.3, 0.1))
	var gi_pixel := Vector2i(camera.unproject_position(gi_disabled.global_position))
	var lit := traced.get_pixelv(gi_pixel)
	_check(absf(lit.r - 0.9) * 255.0 > 8.0 * SPOT_TOLERANCE,
			"phase %s: the gi_mode-disabled box is left out of the mirror (pixel %s keeps Godot's lit %s)" % [phase, gi_pixel, lit.to_html(false)])
	_check_color("phase %s: the unshaded view draws the gi_mode-disabled box" % phase, unshaded, gi_pixel, Color(0.9, 0.9, 0.9))
	if phase != "A":
		var where := traced.get_pixelv(sphere_pixel)
		_check(absf(where.g - 0.7) * 255.0 > 8.0 * SPOT_TOLERANCE,
				"phase %s: the freed sphere is gone (pixel %s shows %s)" % [phase, sphere_pixel, where.to_html(false)])
	_check_save_on_failure(phase, traced, unshaded)


func _differing_pixels(a: Image, b: Image) -> int:
	var count := 0
	for y in a.get_height():
		for x in a.get_width():
			var p := a.get_pixel(x, y)
			var q := b.get_pixel(x, y)
			if maxf(maxf(absf(p.r - q.r), absf(p.g - q.g)), absf(p.b - q.b)) * 255.0 > TOLERANCE:
				count += 1
	return count


func _check_color(what: String, image: Image, pixel: Vector2i, expected: Color) -> void:
	var got := image.get_pixelv(pixel)
	var diff := maxf(maxf(absf(got.r - expected.r), absf(got.g - expected.g)), absf(got.b - expected.b)) * 255.0
	_check(diff <= SPOT_TOLERANCE, "%s (pixel %s: %s, want %s)" % [what, pixel, got.to_html(false), expected.to_html(false)])


# Screen-space bounds of an instance's AABB, grown by two pixels.
func _screen_rect(instance: MeshInstance3D) -> Rect2i:
	var aabb := instance.global_transform * instance.get_aabb()
	var rect := Rect2(camera.unproject_position(aabb.position), Vector2.ZERO)
	for i in 8:
		rect = rect.expand(camera.unproject_position(aabb.get_endpoint(i)))
	return Rect2i(rect.grow(2.0))


func _check_save_on_failure(phase: String, traced: Image, unshaded: Image) -> void:
	var dir := OS.get_environment("SCENE_MIRROR_OUT")
	if failures > 0 and dir != "":
		traced.save_png(dir.path_join("ray_traced_%s.png" % phase))
		unshaded.save_png(dir.path_join("unshaded_%s.png" % phase))


func _check(condition: bool, what: String) -> void:
	if condition:
		print("ok: ", what)
	else:
		_fail(what)


func _fail(what: String) -> void:
	failures += 1
	printerr("FAILED: ", what)
