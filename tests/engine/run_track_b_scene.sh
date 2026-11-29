#!/usr/bin/env bash
# Checks which surfaces Track B owns and how it packs them (PrismSceneRenderer, engine patch 0012), and prints PASS
# or FAIL:
#   - in a scene of imported meshes with baked meshlets, Track B owns exactly the surfaces it can draw: their own
#     opaque or alpha-scissor BaseMaterial3D within what GpuPbrMaterial holds, on a plain MeshInstance3D. Forward+
#     keeps the rest, and draws exactly that many objects fewer than with Track B off;
#   - the instances, materials and texture slots it packs match tests/shader_harness/track_b.py's layouts for the
#     scene's transforms, meshlet counts and material values;
#   - a material whose textures don't fit in the 256 slots stays on Forward+ and takes none of them.
#
# Usage: tests/engine/run_track_b_scene.sh <custom-editor>
# Needs numpy. Point VK_DRIVER_FILES at lavapipe to run without a GPU. An empty VK_INSTANCE_LAYERS turns the
# validation layer off.
set -uo pipefail

USAGE="usage: run_track_b_scene.sh <custom-editor>"
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "$USAGE"
  exit 0
fi
GODOT="$(realpath "${1:?$USAGE}")"
DIR="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PROJECT="$WORK/project"
LOG="$WORK/log"
# shellcheck source=tests/engine/godot_runs.sh
source "$DIR/godot_runs.sh"

mkdir -p "$PROJECT"
cp "$DIR/meshlet_import.gd" "$DIR/track_b_scene.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://track_b_scene.gd" id="1"]

[node name="TrackBScene" type="Node"]
script = ExtResource("1")
EOF
cat > "$PROJECT/make_glb.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://meshlet_import.gd" id="1"]

[node name="MakeGlb" type="Node"]
script = ExtResource("1")
EOF

run "making the .glb" "$GODOT" --headless --path "$PROJECT" res://make_glb.tscn -- --make-glb="$PROJECT/meshes.glb"
run_editor "the import" "$GODOT" --headless --path "$PROJECT" --import
ls "$PROJECT"/.godot/imported/meshes.glb-*.scn > /dev/null 2>&1 || fail "the import wrote no scene"

objects() {
  sed -n 's/^TRACK_B_SCENE_OBJECTS: //p' "$LOG"
}

# $1 names the scene, the rest are its arguments. Renders it with Track B off, then forced on with the dump, and
# compares the two.
check() {
  local scene="$1"
  shift
  rm -rf "$WORK/dump" "$WORK/expected.json"
  mkdir -p "$WORK/dump"
  run "$scene with Track B off" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- --prism-trackb=off "$@"
  no_validation_errors "$scene with Track B off"
  local off
  off=$(objects)

  run "$scene with Track B forced on" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" \
    -- --prism-trackb=force --prism-trackb-dump="$WORK/dump" --expected="$WORK/expected.json" "$@"
  no_validation_errors "$scene with Track B forced on"
  grep -q "^\[Prism RP\] Track B took a 320x180 view\.$" "$LOG" || fail "Track B didn't take $scene's view"
  local on
  on=$(objects)

  if [[ -z "$off" || -z "$on" || ! -s "$WORK/dump/scene.json" || ! -s "$WORK/expected.json" ]]; then
    fail "$scene didn't report its objects, or wrote no dump"
    return
  fi
  python3 "$DIR/check_track_b_scene.py" "$WORK/expected.json" "$WORK/dump/scene.json" "$off" "$on" \
    || fail "$scene's packed buffers or object counts are wrong"
}

check "the mixed scene"
check "the texture overflow" --overflow

if [[ "$failed" -ne 0 ]]; then
  echo "TRACK_B_SCENE_TEST: FAIL"
  exit 1
fi
echo "TRACK_B_SCENE_TEST: PASS"
