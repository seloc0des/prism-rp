#!/usr/bin/env bash
# Checks Track B's cluster LOD cut (vis_cull_meshlets picking a level per part of each surface) and prints PASS or
# FAIL: a bumpy terrain running into the distance and a sphere, drawn with a coarse threshold so the cut mixes full-detail and
# coarser meshlets, show no crack in the visibility buffer; full detail (--prism-trackb-lod=off) draws only full-detail
# meshlets and more of them; the two cover the same pixels but for a thin band along silhouettes; the LOD debug view
# paints full-detail meshlets one colour and coarser ones others; no run prints a validation error.
#
# Usage: tests/engine/run_track_b_lod.sh <custom-editor>
# Needs numpy. Point VK_DRIVER_FILES at lavapipe to run without a GPU. An empty VK_INSTANCE_LAYERS turns the
# validation layer off.
set -uo pipefail

USAGE="usage: run_track_b_lod.sh <custom-editor>"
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
cp "$DIR/track_b_lod.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://track_b_lod.gd" id="1"]

[node name="TrackBLod" type="Node"]
script = ExtResource("1")
EOF
run "making the .glb" "$GODOT" --headless --path "$PROJECT" -- --make-glb="$PROJECT/lod.glb"
run_editor "the import" "$GODOT" --headless --path "$PROJECT" --import
ls "$PROJECT"/.godot/imported/lod.glb-*.scn > /dev/null 2>&1 || fail "the import wrote no scene"

# $1 describes the run, the rest are its user arguments.
render() {
  local what="$1"
  shift
  run "$what" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- "$@"
  no_validation_errors "$what"
  grep -q "^TRACK_B_LOD: DONE$" "$LOG" || fail "$what didn't finish"
}

mkdir -p "$WORK/lod" "$WORK/off" "$WORK/view"
# Each run names its meshes' RIDs in its own dump: RIDs differ between runs.
render "the scene with a coarse LOD threshold" --prism-trackb=force --threshold=3 --prism-trackb-dump="$WORK/lod" \
  --meshes="$WORK/lod/meshes.json"
render "the scene at full detail" --prism-trackb=force --threshold=3 --prism-trackb-lod=off --prism-trackb-dump="$WORK/off" \
  --meshes="$WORK/off/meshes.json"
render "the LOD debug view" --prism-trackb=force --threshold=3 --prism-trackb-view=lod --prism-trackb-dump="$WORK/view" \
  --meshes="$WORK/view/meshes.json" --screenshot="$WORK/view.rgba"
for file in lod/meshes.json off/meshes.json view/meshes.json view/vis.bin view.rgba lod/vis.bin lod/phase1_visible.bin lod/phase2_visible.bin off/vis.bin off/phase1_visible.bin; do
  [[ -s "$WORK/$file" ]] || fail "no $file was written"
done
if [[ "$failed" -eq 0 ]]; then
  python3 "$DIR/check_track_b_lod.py" --lod "$WORK/lod" --off "$WORK/off" --view "$WORK/view" --view-shot "$WORK/view.rgba" \
    || fail "the LOD cut has cracks or doesn't pick levels"
fi

if [[ "$failed" -ne 0 ]]; then
  echo "TRACK_B_LOD_TEST: FAIL"
  exit 1
fi
echo "TRACK_B_LOD_TEST: PASS"
