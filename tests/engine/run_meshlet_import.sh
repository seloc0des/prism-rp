#!/usr/bin/env bash
# Checks Track B meshlet baking (engine patch 0009 and the module's import plugin) and prints PASS or FAIL:
#   - the custom editor imports a small .glb with the "track_b/meshlets" option on by default and bakes meshlets into
#     each triangle surface, while a line surface stays without them;
#   - with Track B forced on, mesh storage uploads every surface's data, and read back from the GPU it matches the
#     surface's arrays; its meshlets match PrismMeshletBuilder's for the same arrays byte for byte;
#   - freeing meshes and adding others reuses the upload buffers without disturbing what's in them, a mesh saved and
#     loaded again keeps its data, and mesh storage drops broken data with one error per surface;
#   - an exported release template loads the same data, with the same counts and hashes, and drops it when Track B
#     is off;
#   - stock Godot runs the scene and opens the project in its editor without errors, and without the data;
#   - a re-import bakes byte-identical data, and with the option off the import bakes nothing.
#
# Usage: tests/engine/run_meshlet_import.sh <custom-editor> <custom-release-template> <stock-godot-editor>
# Build the GDExtension first (addons/prism_rp/bin). Point VK_DRIVER_FILES at lavapipe to run without a GPU. An empty
# VK_INSTANCE_LAYERS turns the validation layer off.
set -uo pipefail

USAGE="usage: run_meshlet_import.sh <custom-editor> <custom-release-template> <stock-godot-editor>"
GODOT="$(realpath "${1:?$USAGE}")"
TEMPLATE="$(realpath "${2:?$USAGE}")"
STOCK="$(realpath "${3:?$USAGE}")"
DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$DIR/../.." && pwd)"
export VK_INSTANCE_LAYERS="${VK_INSTANCE_LAYERS-VK_LAYER_KHRONOS_validation}"

# CI has Xvfb; a developer machine without it gets a real window.
WRAP=()
if command -v xvfb-run > /dev/null; then
  WRAP=(xvfb-run -a -s "-screen 0 1280x720x24")
fi
VULKAN=(--rendering-driver vulkan --audio-driver Dummy --resolution 320x180)

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
PROJECT="$WORK/project"
LOG="$WORK/log"
failed=0

fail() {
  echo "FAIL: $1"
  failed=1
}

# $1 describes the run, the rest is the command. Its output stays in $LOG. A script that fails to load leaves the
# scene running, so every run has a time limit.
run() {
  local what="$1"
  shift
  timeout 300 "$@" 2>&1 | tee "$LOG"
  local status=${PIPESTATUS[0]}
  [ "$status" -eq 0 ] || fail "$what exited with status $status"
  grep -q "SCRIPT ERROR" "$LOG" && fail "$what printed a script error"
  grep -q "^ERROR: " "$LOG" && fail "$what printed an engine error"
}

# For the editor's own runs (import, export, opening a project). Godot 4.7's editor can abort as it quits a headless
# run: a documentation-cache load deferred during the first scan reaches EditorNode after it's gone, which prints
# 'Parameter "singleton" is null' in is_cmdline_mode. Stock Godot does it too, mostly while the cache is still being
# built. That ending, and only that one, counts as a finished run; the steps after each run check what it wrote.
run_editor() {
  local what="$1"
  shift
  timeout 300 "$@" 2>&1 | tee "$LOG"
  local status=${PIPESTATUS[0]}
  local race=0
  grep -qF "at: is_cmdline_mode (editor/editor_node.cpp:" "$LOG" && race=1
  if [ "$status" -ne 0 ] && ! { [ "$status" -eq 134 ] && [ "$race" -eq 1 ]; }; then
    fail "$what exited with status $status"
  fi
  grep -q "SCRIPT ERROR" "$LOG" && fail "$what printed a script error"
  sed '/^ERROR: Parameter "singleton" is null\.$/{N;/is_cmdline_mode (editor\/editor_node\.cpp:/d;}' "$LOG" \
    | grep -q "^ERROR: " && fail "$what printed an engine error"
}

# Also for runs of the custom binaries, whose Vulkan use is under test.
no_validation_errors() {
  grep -qE "VUID-|SYNC-HAZARD" "$LOG" && fail "$1 printed a validation error"
}

passed() {
  grep -q "MESHLET_IMPORT_TEST: PASS" "$LOG" || fail "$1 did not pass its checks"
}

surface_lines() {
  grep -E "^MESHLET_IMPORT: [^ ]+/[0-9]+: " "$LOG"
}

# With --verbose, mesh storage logs each surface it uploads; the scene script prints how many it handed over.
uploads_match() {
  local expected uploaded
  expected=$(sed -n 's/^MESHLET_IMPORT_UPLOADS: //p' "$LOG")
  uploaded=$(grep -c "^\[Prism RP\] Track B uploaded a surface: " "$LOG")
  { [ -n "$expected" ] && [ "$uploaded" -eq "$expected" ]; } \
    || fail "$1 uploaded $uploaded surfaces to the GPU, expected ${expected:-a count}"
}

mkdir -p "$PROJECT"
cp "$DIR/meshlet_import.gd" "$PROJECT/"
printf 'config_version=5\n\n[application]\n\nrun/main_scene="res://main.tscn"\n' > "$PROJECT/project.godot"
cat > "$PROJECT/main.tscn" << 'EOF'
[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://meshlet_import.gd" id="1"]

[node name="MeshletImport" type="Node"]
script = ExtResource("1")
EOF

run "making the .glb" "$GODOT" --headless --path "$PROJECT" -- --make-glb="$PROJECT/meshes.glb"
[ -s "$PROJECT/meshes.glb" ] || fail "no .glb was written"

run_editor "the import" "$GODOT" --headless --path "$PROJECT" --import
grep -qx "track_b/meshlets=true" "$PROJECT/meshes.glb.import" || fail "the import option isn't on by default"
ls "$PROJECT"/.godot/imported/meshes.glb-*.scn > /dev/null 2>&1 || fail "the import wrote no scene"

# Not --headless: headless forces the dummy renderer, which keeps the data on the CPU. Forcing Track B on is what
# makes mesh storage upload it.
mkdir -p "$WORK/scratch-editor" "$WORK/scratch-template"
run "the custom editor's check" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --verbose --path "$PROJECT" \
  -- --prism-trackb=force --expect=meshlets --scratch="$WORK/scratch-editor"
passed "the custom editor's check"
no_validation_errors "the custom editor's check"
uploads_match "the custom editor's check"
surface_lines > "$WORK/editor.lines"
baked=$(grep -c ": [0-9]* meshlets, " "$WORK/editor.lines")
[ "$baked" -eq 4 ] || fail "expected 4 surfaces with meshlets, saw $baked"
grep -qx "MESHLET_IMPORT: Mixed/1: none" "$WORK/editor.lines" || fail "the line surface isn't the one without meshlets"

# Godot 4.7 gives imported nodes new random unique_id values on every import, so the scene files always differ; the
# data has to match. Headless is enough here: the dummy renderer keeps the data as loaded.
rm -rf "$PROJECT/.godot/imported"
run_editor "the re-import" "$GODOT" --headless --path "$PROJECT" --import
run "the check after the re-import" "$GODOT" --headless --path "$PROJECT" -- --expect=meshlets
passed "the check after the re-import"
surface_lines > "$WORK/reimport.lines"
cmp -s "$WORK/editor.lines" "$WORK/reimport.lines" || fail "the re-import baked different data"

cat > "$PROJECT/export_presets.cfg" << EOF
[preset.0]

name="Linux"
platform="Linux"
runnable=true
dedicated_server=false
custom_features=""
export_filter="all_resources"
include_filter=""
exclude_filter=""
export_path="$WORK/export/game.x86_64"
encrypt_pck=false
encrypt_directory=false

[preset.0.options]

custom_template/debug=""
custom_template/release="$TEMPLATE"
binary_format/architecture="x86_64"
binary_format/embed_pck=false
EOF
mkdir -p "$WORK/export"
run_editor "the export" "$GODOT" --headless --path "$PROJECT" --export-release Linux "$WORK/export/game.x86_64"
run "the release template's check" "${WRAP[@]}" "$WORK/export/game.x86_64" "${VULKAN[@]}" --verbose \
  -- --prism-trackb=force --expect=meshlets --scratch="$WORK/scratch-template"
passed "the release template's check"
no_validation_errors "the release template's check"
uploads_match "the release template's check"
surface_lines > "$WORK/template.lines"
cmp -s "$WORK/editor.lines" "$WORK/template.lines" || fail "the release template read back different data than the editor"
# With Track B off, a game has no use for the data.
run "the release template with Track B off" "${WRAP[@]}" "$WORK/export/game.x86_64" "${VULKAN[@]}" -- --expect=none
passed "the release template with Track B off"

# Broken data has to be dropped with one error each, and nothing else may go wrong.
timeout 300 "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- --prism-trackb=force --malformed 2>&1 | tee "$LOG"
status=${PIPESTATUS[0]}
[ "$status" -eq 0 ] || fail "the broken-data check exited with status $status"
passed "the broken-data check"
no_validation_errors "the broken-data check"
cases=$(sed -n 's/^MESHLET_IMPORT_MALFORMED: //p' "$LOG")
dropped=$(grep -c "^ERROR: Mesh '.*': dropped the Track B data of surface 0 because " "$LOG")
{ [ -n "$cases" ] && [ "$dropped" -eq "$cases" ]; } || fail "mesh storage dropped $dropped of ${cases:-the} broken copies with an error"
grep "^ERROR: " "$LOG" | grep -vq "dropped the Track B data" && fail "the broken-data check printed another engine error"

# On copies: stock Godot's editor may re-import the .glb its own way, and the option-off import runs without the
# GDExtension added below.
cp -r "$PROJECT" "$WORK/stock"
rm -f "$WORK/stock/export_presets.cfg"
cp -r "$PROJECT" "$WORK/off"
run "stock Godot's run" "${WRAP[@]}" "$STOCK" "${VULKAN[@]}" --path "$WORK/stock" -- --expect=none
passed "stock Godot's run"
run_editor "stock Godot's editor" "$STOCK" --headless --editor --quit --path "$WORK/stock"

# extension_list.cfg is what loads the GDExtension. An import pass would write it too, but a project's first import
# with the GDExtension aborts on exit, in stock Godot as well.
mkdir -p "$PROJECT/addons"
ln -s "$REPO/addons/prism_rp" "$PROJECT/addons/prism_rp"
printf 'res://addons/prism_rp/prism_rp.gdextension\n' > "$PROJECT/.godot/extension_list.cfg"
run "the check against PrismMeshletBuilder" "${WRAP[@]}" "$GODOT" "${VULKAN[@]}" --path "$PROJECT" -- --expect=meshlets --reference
passed "the check against PrismMeshletBuilder"
no_validation_errors "the check against PrismMeshletBuilder"

sed -i 's|^track_b/meshlets=true$|track_b/meshlets=false|' "$WORK/off/meshes.glb.import"
run_editor "the import with the option off" "$GODOT" --headless --path "$WORK/off" --import
run "the check with the option off" "$GODOT" --headless --path "$WORK/off" -- --expect=none
passed "the check with the option off"

if [ "$failed" -ne 0 ]; then
  echo "FAIL"
  exit 1
fi
echo "PASS"
