#!/bin/bash
# One-shot closed loop of the real-robot fine-tuned VLA (2026-11-17). Unlike a run from the simulation home posture, this script **starts from the demonstration start posture**
# (all demonstrations start from this kind of posture, joint 6 = 3.4 deg); the safety boxes are the envelope of the demonstrations widened by 1 cm
# (flange x 0.03-0.51 / y -0.07-0.03 / z 0.10-0.28; fingertip x<=0.66 |y|<=0.08 z 0.05-0.27).
# Prerequisites: GR00T service up (HB_POLICY_PORT, default 5657, or --port), follower CAN interface UP, piece on the pickup station, cabinet content as required by the round.
# Usage (run in your own terminal; q + Enter = stop, the arm holds): bash real/run_vla_real_ft.sh --instr "pick up the relay and place it at the near end" [--chunks 40] [--dry]
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
PY=$APY; LOGD=$REAL_LOG; mkdir -p $LOGD
TS=$(date +%m%d_%H%M%S)
echo "== 1/3 arm"; $PY $REAL_DIR/piper/piper_arm.py --follower --enable --can-ctrl | grep -E "feedback|enable|ctrl_mode|joint_deg" || exit 1
PORT=$HB_POLICY_PORT; _a=("$@"); for ((i=0;i<${#_a[@]};i++)); do [ "${_a[$i]}" = "--port" ] && PORT=${_a[$((i+1))]}; done; ss -ltn | grep -q ":$PORT " || { echo "GR00T service on port $PORT is not up"; exit 1; }
echo "== 1.5/3 arm back to the demonstration start posture (arm and hand return to zero before every run)"
$PY $REAL_DIR/piper/piper_goto.py --q 0,0,0,0,20,3.4 --speed 10 --waypoints 4 --go | grep -E "done|abnormal|timeout|not moving|fault" || exit 1
echo "== 2/3 hand bridge"
cleanup(){ echo; echo "stopping"; [ -n "${BR:-}" ] && kill $BR 2>/dev/null; }
trap cleanup EXIT INT TERM
$PY $REAL_DIR/piper/revo2_udp_bridge.py > $REAL_TMP/revo2_bridge.log 2>&1 &
BR=$!; sleep 1.5; kill -0 $BR 2>/dev/null || { echo "hand bridge failed to start:"; cat $REAL_TMP/revo2_bridge.log; exit 1; }
echo "== 2.5/3 hand back to the open posture of the demonstrations (after the previous run the fingers may be half closed and the policy would think it already holds a piece)"
$PY - <<'PYEOF'
import os, socket, struct, time
CMD, FB = int(os.environ["HB_UDP_HAND_CMD"]), int(os.environ["HB_UDP_HAND_FB"])
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.settimeout(0.2)
try: rx.bind(("127.0.0.1", FB))
except OSError: rx = None
OPEN = [0.85, 0.0, 0.08, 0.18, 0.95, 0.95]      # quest order [base rotation, flex, index, middle, ring, little], open posture of the first demonstration frame
t0 = time.time(); meas = None
while time.time() - t0 < 3.0:
    tx.sendto(struct.pack("6f", *OPEN), ("127.0.0.1", CMD)); time.sleep(0.05)
    if rx is not None:
        try: meas = struct.unpack("12f", rx.recv(64)[:48])[:6]
        except Exception: pass
print("[hand] open posture sent 3 s; measured", [round(v, 2) for v in meas] if meas else "n/a")
PYEOF
echo "== 3/3 VLA (starts from the current posture; q + Enter = stop)"
SEED=${SEED_BASE:--1}; echo "[vla] seed base $SEED (-1 = fixed 0 for every chunk, the convention since 11-17)"; $PY $REAL_DIR/vla_real.py --seed $SEED "$@" --box 0.03,0.51,-0.07,0.03,0.10,0.28 --tip-box 0.66,0.08,0.05,0.27 --speed ${VLA_SPEED:-40} --log $LOGD/vla_$TS.npz 2>&1 | tee -a $LOGD/vla_$TS.log $LOGD/all.log
