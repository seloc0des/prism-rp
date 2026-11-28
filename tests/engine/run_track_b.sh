#!/usr/bin/env bash
# Checks the Track B switch of the custom editor and prints PASS or FAIL:
#   - the project setting exists with the default Off (headless, no GPU needed);
#   - on Vulkan, each run logs exactly one "[Prism RP] Track B:" line, which names the mode and where it came
#     from (the setting by default, the command line for --prism-trackb=auto and force), the mesh GPU path
#     lavapipe offers, and the renderer: stock for off, Prism's with Track B dormant for auto, and Prism's with
#     Track B active for force;
#   - force gives Track B a plain view and leaves a 2x MSAA view to Forward+;
#   - with no meshlet meshes, auto and force render track_b_frame.gd's scene byte-identical to off.
#
# Usage: tests/engine/run_track_b.sh <custom-godot-editor-binary>
# Point VK_DRIVER_FILES at lavapipe to run without a GPU.
set -uo pipefail

GODOT="${1:?usage: run_track_b.sh <custom-godot-editor-binary>}"
DIR="$(cd "$(dirname "$0")" && pwd)"

# CI has Xvfb; a developer machine without it gets a real window.
WRAP=()
if command -v xvfb-run > /dev/null; then
  WRAP=(xvfb-run -a -s "-screen 0 1280x720x24")
fi

LOG="$(mktemp)"
FRAMES="$(mktemp -d)"
# The frame script runs in an empty project. Without one, the editor binary opens the project manager over it.
PROJECT="$(mktemp -d)"
trap 'rm -rf "$LOG" "$FRAMES" "$PROJECT"' EXIT
printf 'config_version=5\n' > "$PROJECT/project.godot"
failed=0

fail() {
  echo "FAIL: $1"
  failed=1
}

expect_once() {
  local count
  count=$(grep -cF "$1" "$LOG")
  [ "$count" -eq 1 ] || fail "expected '$1' exactly once, saw $count"
}

expect_none() {
  grep -qF "$1" "$LOG" && fail "expected no '$1'"
}

same_frame() {  # $1 = mode whose frame must match off's
  cmp -s "$FRAMES/off.png" "$FRAMES/$1.png" || fail "the $1 frame differs from the off frame"
}

"$GODOT" --headless --script "$DIR/track_b_setting.gd" 2>&1 | tee "$LOG"
grep -q "TRACK_B_SETTING_TEST: PASS" "$LOG" || fail "the Track B setting check did not pass"

# Not --headless: headless forces the dummy renderer, which never creates the scene renderer.
run_vulkan() {  # $1 = frame name, remaining = script user arguments
  local out="$FRAMES/$1.png"
  shift
  "${WRAP[@]}" "$GODOT" --rendering-driver vulkan --resolution 320x180 --fixed-fps 60 --path "$PROJECT" \
    --script "$DIR/track_b_frame.gd" -- --out="$out" "$@" 2>&1 | tee "$LOG"
  local status=${PIPESTATUS[0]}
  [ "$status" -eq 0 ] || fail "the run with '$*' exited with status $status"
  expect_once "[Prism RP] Track B:"
  grep -q "Forward+ - Using Device" "$LOG" || fail "the Vulkan Forward+ renderer did not start"
  grep -qE "SCRIPT ERROR|VUID-|FAILED:" "$LOG" && fail "the run printed a script error, validation error or failed check"
  [ -s "$out" ] || fail "the run with '$*' saved no frame"
}

run_vulkan off
expect_once "[Prism RP] Track B: off (setting) | GPU path: mesh | renderer: stock"
expect_none "[Prism RP] Track B took"

run_vulkan auto --prism-trackb=auto
expect_once "[Prism RP] Track B: auto (command line) | GPU path: mesh | renderer: Prism, Track B dormant"
expect_none "[Prism RP] Track B took"
expect_none "[Prism RP] Track B left"
same_frame auto

run_vulkan force --prism-trackb=force
expect_once "[Prism RP] Track B: force (command line) | GPU path: mesh | renderer: Prism, Track B active"
expect_once "[Prism RP] Track B took a "
expect_none "[Prism RP] Track B left"
same_frame force

run_vulkan force_msaa --prism-trackb=force --msaa
expect_once "[Prism RP] Track B left a "
expect_once "view to Forward+: MSAA is on."
expect_none "[Prism RP] Track B took"

if [ "$failed" -ne 0 ]; then
  echo "FAIL"
  exit 1
fi
echo "PASS"
