#!/bin/bash
# Environment of the real-robot scripts. Source it (it sources scripts/env.sh first):
#   source real/env.sh
# Override any variable in your shell before sourcing. The python side reads the same names (real/real_config.py).
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"                 # ROOT, HB_DIR, OUT, DATA, APY, GPY, GROOT_DIR
export REAL_DIR=${REAL_DIR:-"$ROOT/real"}                                 # real-robot code
export REAL_DATA=${REAL_DATA:-"$DATA/real"}                               # raw demonstration episodes (ep_*.npz per session directory)
export REAL_LOG=${REAL_LOG:-"$OUT/vla_real_ft"}                           # closed-loop run logs (npz + mp4 + text log)
export C2_REAL=${C2_REAL:-"$OUT/c2_real"}                                 # C2 online streams and offline evaluation outputs
export REAL_TMP=${REAL_TMP:-/tmp}                                         # bridge/recorder logs, stdin fifo of the closed-loop unit
export MODELS=${MODELS:-"$ROOT/models"}                                   # GR00T base weights and the merged base
export GROOT_RUNS=${GROOT_RUNS:-"$ROOT/groot_runs"}                       # fine-tuning runs (checkpoints)
# hardware (defaults are the values of the paper's workcell; camera serial numbers have no default)
export HB_CAN_FOLLOWER=${HB_CAN_FOLLOWER:-can0}                           # follower arm (carries the Revo2 hand)
export HB_CAN_LEADER=${HB_CAN_LEADER:-can1}                               # leader arm (demonstrations only)
export HB_OBSTACLE_PORT=${HB_OBSTACLE_PORT:-/dev/ttyUSB0}                 # Arduino Nano of the obstacle servo
export HB_CAM_CAB_SERIAL=${HB_CAM_CAB_SERIAL:-SET_HB_CAM_CAB_SERIAL}      # in-cabinet D405 serial number
export HB_CAM_WRIST_SERIAL=${HB_CAM_WRIST_SERIAL:-SET_HB_CAM_WRIST_SERIAL} # wrist D405 serial number
export HB_MOUSE_DEV=${HB_MOUSE_DEV:-/dev/input/by-id/usb-Xiaomi_Mi_USB_Receiver-event-mouse}   # evdev node of the teleoperation mouse
export HB_UDP_HAND_CMD=${HB_UDP_HAND_CMD:-5020} HB_UDP_ARM_CMD=${HB_UDP_ARM_CMD:-5021}
export HB_UDP_HAND_FB=${HB_UDP_HAND_FB:-5022} HB_UDP_ARM_FB=${HB_UDP_ARM_FB:-5023}
export HB_UDP_REC_CTRL=${HB_UDP_REC_CTRL:-5030}
export HB_POLICY_PORT=${HB_POLICY_PORT:-5657}                             # GR00T inference service used by run_vla_real_ft.sh unless --port is given
mkdir -p "$REAL_LOG"
