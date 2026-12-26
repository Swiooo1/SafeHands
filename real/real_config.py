"""Site configuration of the real workcell (PiPER arm + Revo2 hand + two RealSense D405 + obstacle servo board).

Every machine-specific value used by the real-robot code lives here and can be overridden with an
environment variable (see also real/env.sh, which exports the same names for the shell scripts):

  HB_CAN_FOLLOWER     socketcan interface of the follower arm (the arm that carries the hand)   default can0
  HB_CAN_LEADER       socketcan interface of the leader arm (demonstrations only)               default can1
  HB_OBSTACLE_PORT    serial port of the Arduino Nano that drives the obstacle servo            default /dev/ttyUSB0
  HB_CAM_CAB_SERIAL   serial number of the in-cabinet D405 (no default: set it for your camera)
  HB_CAM_WRIST_SERIAL serial number of the wrist D405      (no default: set it for your camera)
  HB_UDP_HAND_CMD     UDP port: hand command, 6 float32 fractions      -> revo2_udp_bridge      default 5020
  HB_UDP_ARM_CMD      UDP port: arm end-effector target                -> piper_udp_bridge      default 5021
  HB_UDP_HAND_FB      UDP port: hand feedback, 12 float32              <- revo2_udp_bridge      default 5022
  HB_UDP_ARM_FB       UDP port: arm measured end-effector pose         <- piper_udp_bridge      default 5023
  HB_UDP_REC_CTRL     UDP port: text control of the recorder           -> record_real           default 5030
  HB_POLICY_PORT      ZMQ port of the GR00T inference service                                   default 5657

Importing this module also puts <repo>/safehands (simulation shield, c2_expo, paths), real/, real/devices and
real/piper on sys.path, so the real-robot scripts can be started from any working directory.
"""
import os
import sys

REAL_DIR = os.path.dirname(os.path.abspath(__file__))
HB_DIR = os.path.join(os.path.dirname(REAL_DIR), 'safehands')
for _p in (HB_DIR, os.path.join(REAL_DIR, 'devices'), os.path.join(REAL_DIR, 'piper'), REAL_DIR):
    if _p not in sys.path: sys.path.insert(0, _p)
from paths import ROOT, OUT, DATA, hb_out, hb_data   # noqa: E402,F401   repository-relative paths (safehands/paths.py)

CAN_FOLLOWER = os.environ.get('HB_CAN_FOLLOWER', 'can0')
CAN_LEADER = os.environ.get('HB_CAN_LEADER', 'can1')
OBSTACLE_PORT = os.environ.get('HB_OBSTACLE_PORT', '/dev/ttyUSB0')
CAM_CAB_SERIAL = os.environ.get('HB_CAM_CAB_SERIAL', 'SET_HB_CAM_CAB_SERIAL')
CAM_WRIST_SERIAL = os.environ.get('HB_CAM_WRIST_SERIAL', 'SET_HB_CAM_WRIST_SERIAL')
UDP_HAND_CMD = int(os.environ.get('HB_UDP_HAND_CMD', '5020'))
UDP_ARM_CMD = int(os.environ.get('HB_UDP_ARM_CMD', '5021'))
UDP_HAND_FB = int(os.environ.get('HB_UDP_HAND_FB', '5022'))
UDP_ARM_FB = int(os.environ.get('HB_UDP_ARM_FB', '5023'))
UDP_REC_CTRL = int(os.environ.get('HB_UDP_REC_CTRL', '5030'))
POLICY_PORT = int(os.environ.get('HB_POLICY_PORT', '5657'))
REAL_LOG_DIR = os.environ.get('REAL_LOG', hb_out('vla_real_ft'))        # closed-loop run logs (npz + mp4)
C2_REAL_DIR = os.environ.get('C2_REAL', hb_out('c2_real'))              # online streams and offline evaluation outputs of the real C2 runs
