#!/bin/bash
# Shared environment for the SafeHands experiment scripts. Source this file first:
#   source scripts/env.sh
# Override any variable in your shell before sourcing if your layout differs.
export ROOT=${ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"}   # repository root
export HB_DIR=${HB_DIR:-"$ROOT/safehands"}                                  # python code (run scripts from here)
export OUT=${OUT:-"$ROOT/output"}                                           # experiment outputs and checkpoints
export DATA=${DATA:-"$ROOT/data"}                                           # raw demonstration stages
export APY=${APY:-python}                                                   # python of the simulation env (afr-vla)
export GPY=${GPY:-python}                                                   # python of the GR00T env
export GROOT_DIR=${GROOT_DIR:-"$ROOT/third_party/Isaac-GR00T"}              # patched Isaac-GR00T checkout
export SAFEHANDS_ROOT="$ROOT" SAFEHANDS_OUT="$OUT" SAFEHANDS_DATA="$DATA"
export MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$OUT"
