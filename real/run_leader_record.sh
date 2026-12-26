#!/bin/bash
# One-shot demonstration recording with leader-follower arms (2026-11-14): enable the follower -> hand bridge -> recorder (background, UDP control) -> leader-follower relay (foreground, the mouse controls hand and recording).
# Prerequisites: HB_CAN_FOLLOWER = follower arm (j6 zero set at the cable-neutral position), HB_CAN_LEADER = leader arm (leader configuration 0xFA, sends frames only while pushed);
#   udev rule of the mouse installed (real/piper/99-teleop-mouse.rules); both D405 idle.
# Usage: bash real/run_leader_record.sh --out $REAL_DATA/<date> [--instr "pick up the relay and place it at the near end"] [--shape relay] [--slot near]
# Mouse: left button grasp/open (the event is written into the episode), right button tightness level, middle button next slot, wheel next piece,
#        back side button start/stop recording, forward side button marks the episode as bad (ev_text=BAD)
# Terminal: q + Enter stops the relay; digits 1/2/3 level; o/c open/close manually. Recorder log $REAL_TMP/record_real.log, hand bridge $REAL_TMP/revo2_bridge.log
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY=$APY; RECP=$HB_UDP_REC_CTRL
OUT=""; INSTR=""; SHAPE=""; SLOT=""; MOUSE=$HB_MOUSE_DEV
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2; shift 2;; --instr) INSTR=$2; shift 2;; --shape) SHAPE=$2; shift 2;; --slot) SLOT=$2; shift 2;; --mouse) MOUSE=$2; shift 2;; *) echo "unknown $1"; exit 1;; esac; done
[ -n "$OUT" ] || { echo "--out is required"; exit 1; }
echo "== 1/4 follower arm"; $PY $REAL_DIR/piper/piper_arm.py --follower --enable --can-ctrl | grep -E "feedback|enable|ctrl_mode" || exit 1
[ -r "$MOUSE" ] || { echo "mouse device not readable: $MOUSE (plugged in? udev rule real/piper/99-teleop-mouse.rules)"; exit 1; }
cleanup(){ echo; echo "stopping"; [ -n "${BR:-}" ] && kill $BR 2>/dev/null; [ -n "${RC:-}" ] && { $PY -c "import socket;socket.socket(socket.AF_INET,socket.SOCK_DGRAM).sendto(b'q',('127.0.0.1',$RECP))"; sleep 1; kill $RC 2>/dev/null; }; }
trap cleanup EXIT INT TERM
echo "== 2/4 hand bridge"; $PY $REAL_DIR/piper/revo2_udp_bridge.py > $REAL_TMP/revo2_bridge.log 2>&1 & BR=$!; sleep 1; kill -0 $BR || { cat $REAL_TMP/revo2_bridge.log; exit 1; }
echo "== 3/4 recorder -> $OUT"; mkdir -p $OUT; $PY $REAL_DIR/piper/record_real.py --out $OUT --no-key --ctrl-port $RECP > $REAL_TMP/record_real.log 2>&1 < /dev/null & RC=$!
for i in $(seq 1 40); do grep -q "ready" $REAL_TMP/record_real.log 2>/dev/null && break; kill -0 $RC 2>/dev/null || { cat $REAL_TMP/record_real.log; exit 1; }; sleep 0.5; done
grep -E "cam|ready" $REAL_TMP/record_real.log
SEND(){ $PY -c "import socket,sys;socket.socket(socket.AF_INET,socket.SOCK_DGRAM).sendto(sys.argv[1].encode(),('127.0.0.1',$RECP))" "$1"; }
[ -n "$INSTR" ] && SEND "meta instr=$INSTR"; [ -n "$SHAPE" ] && SEND "meta shape=$SHAPE"; [ -n "$SLOT" ] && SEND "meta slot=$SLOT"
echo "== 4/4 leader-follower + mouse (back side button = start/stop recording)"
$PY $REAL_DIR/piper/leader_follow.py --go --hand --no-j6 --leader-source ctrl --mouse "$MOUSE" --rec-port $RECP --twist-joint 4 --cab-x 9.9 --box=-0.10,0.70,-0.40,0.40,0.02,0.60 --tip-box 0.99,0.40,0.01,0.70
