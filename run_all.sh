#!/usr/bin/env bash
# run_all.sh - runs the whole experiment and prints a PASS/FAIL summary.
#
# Usage (from the folder that contains nn-accelerator/ and the patch files):
#   bash run_all.sh orig      # stage 1: untouched repo, original tests only
#   bash run_all.sh patched   # stage 2: apply patch, rerun originals + new tests
#
# Expects this layout (see MANUAL.md, Step 4):
#   ~/ca_project/nn-accelerator/        <- git clone of tacari/nn-accelerator
#   ~/ca_project/patch/rtl/*.v          <- my patched systolic_array.v, accelerator_top.v
#   ~/ca_project/patch/tb/tb_mnist_batched.cpp
#   ~/ca_project/patch/sim/Makefile
#   ~/ca_project/patch/model/systolic_model.py

set -u
ROOT="${CA_ROOT:-$HOME/ca_project}"
REPO="$ROOT/nn-accelerator"
PATCH="$ROOT/patch"
STAGE="${1:-orig}"
LOG="$ROOT/logs"
mkdir -p "$LOG"

declare -A RESULT

run() {   # run <label> <make target>
  local label="$1" target="$2"
  echo
  echo "=================== $label ($target) ==================="
  ( cd "$REPO/sim" && make "$target" ) 2>&1 | tee "$LOG/${STAGE}_${target}.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then RESULT[$label]="PASS"; else RESULT[$label]="FAIL (exit $rc)"; fi
}

command -v verilator >/dev/null || { echo "verilator not found - see MANUAL.md Step 2"; exit 1; }
echo "Verilator: $(verilator --version)"
cd "$REPO" || { echo "repo not found at $REPO"; exit 1; }

if [ "$STAGE" = "orig" ]; then
  git checkout -- . 2>/dev/null          # make sure we are on the untouched code
  run "MAC PE"           test_mac_pe
  run "ReLU"             test_relu
  run "Systolic array"   test_systolic
  run "Full accelerator" test_accelerator
  if [ -f data/mnist_test/test_images.hex ]; then
    run "MNIST baseline" test_mnist
  else
    RESULT["MNIST baseline"]="SKIPPED (no data/ - run train + quantize first)"
  fi

elif [ "$STAGE" = "patched" ]; then
  echo "Applying patch files..."
  cp "$PATCH/rtl/systolic_array.v"      rtl/
  cp "$PATCH/rtl/accelerator_top.v"     rtl/
  cp "$PATCH/tb/tb_mnist_batched.cpp"   tb/
  cp "$PATCH/sim/Makefile"              sim/
  mkdir -p model && cp "$PATCH/model/systolic_model.py" model/
  run "Python model"                    model
  run "MAC PE"                          test_mac_pe
  run "ReLU"                            test_relu
  run "Systolic array (patched RTL)"    test_systolic
  run "Full accelerator (patched RTL)"  test_accelerator
  if [ -f data/mnist_test/test_images.hex ]; then
    run "MNIST baseline (patched RTL)"  test_mnist
    run "MNIST batched"                 test_mnist_batched
  else
    RESULT["MNIST baseline (patched RTL)"]="SKIPPED (no data/)"
    RESULT["MNIST batched"]="SKIPPED (no data/)"
  fi
else
  echo "usage: bash run_all.sh orig|patched"; exit 1
fi

echo
echo "====================== SUMMARY ($STAGE) ======================"
for k in "${!RESULT[@]}"; do printf '%-36s %s\n' "$k" "${RESULT[$k]}"; done | sort
echo "Logs saved in $LOG"
echo
echo "Numbers to copy into the report/slides (grep from logs):"
grep -h -i -E "cycles|accuracy|cycles/image" "$LOG"/${STAGE}_test_mnist*.log 2>/dev/null
