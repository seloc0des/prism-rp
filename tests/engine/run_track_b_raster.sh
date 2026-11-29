#!/usr/bin/env bash
# Checks Track B's culling and visibility raster (PrismTrackBRaster, hook A) and prints PASS or FAIL:
#   - every pixel of the visibility buffer names the instance Forward+ draws there in the same scene, mirrored and
#     alpha-tested instances and a two-sided plane seen from behind included, give or take edge pixels;
#   - Track B's depth matches the depth Forward+ writes for the same surfaces;
#   - a sphere hidden behind a wall gets no meshlet drawn: the first phase queues it against last frame's Hi-Z, and
#     the second drops it against this frame's;
#   - once the wall is hidden, the second phase draws the sphere the first phase queued against the old depth;
#   - the instance and meshlet debug views paint what the visibility buffer holds;
#   - an orthographic camera gets the same coverage as Forward+, and a mirrored one is left to Forward+;
#   - no run prints a validation error.
#
# Usage: tests/engine/run_track_b_raster.sh <custom-editor>
# Needs numpy. Point VK_DRIVER_FILES at lavapipe to run without a GPU. An empty VK_INSTANCE_LAYERS turns the
# validation layer off.
set -uo pipefail

USAGE="usage: run_track_b_raster.sh <custom-editor>"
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
cp "$DIR/meshlet_import.gd" "$DIR/track_b_raster.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://track_b_raster.gd" id="1"]

[node name="TrackBRaster" type="Node"]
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

# $1 describes the run, the rest are its user arguments.
render() {
  local what="$1"
  shift
  run "$what" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- "$@"
  no_validation_errors "$what"
  grep -q "^TRACK_B_RASTER: DONE$" "$LOG" || fail "$what didn't finish"
}

mkdir -p "$WORK/force" "$WORK/own-nothing" "$WORK/meshlets" "$WORK/ortho" "$WORK/reveal"
render "the scene with Track B off" --prism-trackb=off --screenshot="$WORK/off.rgba"
render "the scene with Track B forced on" --prism-trackb=force --prism-trackb-view=instances \
  --prism-trackb-dump="$WORK/force" --expected="$WORK/force/expected.json" --screenshot="$WORK/instances.rgba"
grep -q "^\[Prism RP\] Track B took a 320x180 view\.$" "$LOG" || fail "Track B didn't take the view"
render "the scene with Track B owning nothing" --prism-trackb=force --prism-trackb-own=none --prism-trackb-dump="$WORK/own-nothing"
render "the meshlet view" --prism-trackb=force --prism-trackb-view=meshlets \
  --prism-trackb-dump="$WORK/meshlets" --expected="$WORK/meshlets/expected.json" --screenshot="$WORK/meshlets.rgba"
render "the orthographic scene with Track B off" --prism-trackb=off --orthographic --screenshot="$WORK/off-ortho.rgba"
render "the orthographic scene with Track B forced on" --prism-trackb=force --orthographic \
  --prism-trackb-dump="$WORK/ortho" --expected="$WORK/ortho/expected.json"
render "the scene with its wall hidden" --prism-trackb=force --reveal \
  --prism-trackb-dump="$WORK/reveal" --expected="$WORK/reveal/expected.json"
render "the scene with a mirrored camera" --prism-trackb=force --mirror-camera
grep -q "^\[Prism RP\] Track B left a 320x180 view to Forward+: its camera is mirrored\.$" "$LOG" \
  || fail "Track B didn't leave the mirrored camera's view to Forward+"

for file in off.rgba instances.rgba meshlets.rgba off-ortho.rgba force/vis.bin force/depth.bin force/phase2_visible.bin \
    own-nothing/depth.bin meshlets/vis.bin ortho/vis.bin reveal/vis.bin reveal/counters.log; do
  [[ -s "$WORK/$file" ]] || fail "no $file was written"
done
if [[ "$failed" -eq 0 ]]; then
  python3 "$DIR/check_track_b_raster.py" --off "$WORK/off.rgba" --force "$WORK/force" --instances "$WORK/instances.rgba" \
    --own-nothing "$WORK/own-nothing" --meshlets "$WORK/meshlets" --meshlet-view "$WORK/meshlets.rgba" \
    --off-ortho "$WORK/off-ortho.rgba" --ortho "$WORK/ortho" --reveal "$WORK/reveal" \
    || fail "the visibility raster doesn't match Forward+"
fi

if [[ "$failed" -ne 0 ]]; then
  echo "TRACK_B_RASTER_TEST: FAIL"
  exit 1
fi
echo "TRACK_B_RASTER_TEST: PASS"
