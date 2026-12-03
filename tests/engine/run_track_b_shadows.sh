#!/usr/bin/env bash
# Checks that the surfaces Track B owns still cast Godot's shadows onto Forward+'s surfaces, on the custom editor
# binary with the Vulkan validation layers on. Builds a throwaway project around track_b_shadows.gd and imports a .glb
# with Track B meshlets. Then, for a directional, an omni and a spot light, it renders the scene with Track B owning
# nothing, with Track B owning the casters, and with Track B owning them and the light's shadows off, and hands the
# three dumps to check_track_b_shadows.py. Prints TRACK_B_SHADOWS_TEST: PASS or FAIL.
#
# Usage: tests/engine/run_track_b_shadows.sh <custom-editor>
# Needs a GPU path with mesh shaders (lavapipe from Mesa 25.1 qualifies) and python3 with numpy.
set -uo pipefail

USAGE="usage: run_track_b_shadows.sh <custom-editor>"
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
cp "$DIR/meshlet_import.gd" "$DIR/track_b_shadows.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://track_b_shadows.gd" id="1"]

[node name="TrackBShadows" type="Node"]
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
  local what="$1" dump="$2"
  shift 2
  mkdir -p "$dump"
  run "$what" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- --prism-trackb=force --prism-trackb-dump="$dump" "$@"
  no_validation_errors "$what"
  grep -q "^TRACK_B_SHADOWS: DONE$" "$LOG" || fail "$what didn't finish"
}

for light in directional omni spot; do
  render "the $light light with Track B owning nothing" "$WORK/$light-forward" --prism-trackb-own=none --light="$light"
  render "the $light light with Track B owning the casters" "$WORK/$light-force" --light="$light"
  grep -q "^\[Prism RP\] Track B took a 320x180 view\.$" "$LOG" || fail "Track B didn't take the view for the $light light"
  render "the $light light without shadows" "$WORK/$light-unshadowed" --light="$light" --no-shadows

  missing=0
  for file in "$light-forward/color.bin" "$light-forward/readbacks.log" "$light-force/color.bin" \
      "$light-force/readbacks.log" "$light-force/vis.bin" "$light-force/raster.json" "$light-force/scene.json" \
      "$light-unshadowed/color.bin" "$light-unshadowed/readbacks.log"; do
    [[ -s "$WORK/$file" ]] || { fail "no $file was written"; missing=1; }
  done
  if [[ "$missing" -eq 0 ]]; then
    echo "The $light light:"
    python3 "$DIR/check_track_b_shadows.py" --forward "$WORK/$light-forward" --force "$WORK/$light-force" \
      --unshadowed "$WORK/$light-unshadowed" || fail "Track B's casters don't shadow Forward+'s receivers like Forward+'s do, for the $light light"
  fi
done

if [[ "$failed" -ne 0 ]]; then
  echo "TRACK_B_SHADOWS_TEST: FAIL"
  exit 1
fi
echo "TRACK_B_SHADOWS_TEST: PASS"
