# Helpers the engine tests' run scripts source: the Vulkan and Xvfb arguments, and run, run_editor, fail and
# no_validation_errors. Set LOG first; every run writes its output there. Failures set `failed` rather than stop the
# script, so one run reports every problem.

export VK_INSTANCE_LAYERS="${VK_INSTANCE_LAYERS-VK_LAYER_KHRONOS_validation}"

# CI has Xvfb; a developer machine without it gets a real window.
WRAP=()
if command -v xvfb-run > /dev/null; then
  WRAP=(xvfb-run -a -s "-screen 0 1280x720x24")
fi
VULKAN=(--rendering-driver vulkan --audio-driver Dummy --resolution 320x180)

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
