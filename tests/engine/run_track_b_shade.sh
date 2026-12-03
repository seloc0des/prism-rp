#!/usr/bin/env bash
# Checks Track B's normal_roughness resolve and its shading pass on the custom editor binary, with the Vulkan
# validation layers on, synchronization validation included. Builds a throwaway project around track_b_shade.gd, imports a .glb with Track B meshlets,
# renders the scene with Track B owning nothing (Forward+'s own buffers) and with Track B forced on, and hands both
# dumps to check_track_b_shade.py. Prints TRACK_B_SHADE_TEST: PASS or FAIL.
#
# Usage: tests/engine/run_track_b_shade.sh <custom-editor>
# Needs a GPU path with mesh shaders (lavapipe from Mesa 25.1 qualifies) and python3 with numpy.
set -uo pipefail

USAGE="usage: run_track_b_shade.sh <custom-editor>"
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
source "$DIR/godot_runs.sh"
# Synchronization validation too: lavapipe runs the passes one after another, so a missing barrier (the indirect
# dispatches once read their arguments before the classify pass had written them) never shows in its output.
# Through a vk_layer_settings.txt, which every layer version reads, unlike its environment variables.
if [[ -z "${VK_LAYER_SETTINGS_PATH:-}" ]]; then
  printf '%s\n' "khronos_validation.validate_sync = true" \
    "khronos_validation.enables = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT" > "$WORK/vk_layer_settings.txt"
  export VK_LAYER_SETTINGS_PATH="$WORK"
fi

mkdir -p "$PROJECT"
cp "$DIR/meshlet_import.gd" "$DIR/track_b_shade.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://track_b_shade.gd" id="1"]

[node name="TrackBShade" type="Node"]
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

render() {
  local what="$1"
  shift
  run "$what" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- "$@"
  no_validation_errors "$what"
  grep -q "^TRACK_B_SHADE: DONE$" "$LOG" || fail "$what didn't finish"
}

mkdir -p "$WORK/forward" "$WORK/force"
render "the scene with Track B owning nothing" --prism-trackb=force --prism-trackb-own=none --prism-trackb-dump="$WORK/forward"
render "the scene with Track B forced on" --prism-trackb=force --prism-trackb-dump="$WORK/force"
grep -q "^\[Prism RP\] Track B took a 320x180 view\.$" "$LOG" || fail "Track B didn't take the view"

for file in forward/normal_roughness.bin forward/velocity.bin forward/readbacks.log force/vis.bin force/depth.bin \
    force/normal_roughness.bin force/velocity.bin force/color.bin force/shade_counters.bin force/scene.json; do
  [[ -s "$WORK/$file" ]] || fail "no $file was written"
done
if [[ "$failed" -eq 0 ]]; then
  python3 "$DIR/check_track_b_shade.py" --forward "$WORK/forward" --force "$WORK/force" \
    || fail "Track B's normal_roughness or velocity doesn't match Forward+'s"
fi

if [[ "$failed" -ne 0 ]]; then
  echo "TRACK_B_SHADE_TEST: FAIL"
  exit 1
fi
echo "TRACK_B_SHADE_TEST: PASS"
