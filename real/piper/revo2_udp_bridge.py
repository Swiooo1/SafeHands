"""UDP -> real Revo2 hand bridge: receives hand commands on UDP_HAND_CMD (default 5020), sends CAN 0x1B1; returns feedback on UDP_HAND_FB (default 5022).

Convention (shared by vla_real.py, leader_follow.py and the teleoperation front ends):
  UDP_HAND_CMD: 6 x float32 actuator fractions [thumb_rot, thumb_flex, index, middle, ring, little] in [0,1]
  UDP_HAND_FB:  12 x float32 measured [pos6, vel6] (fractions)
Revo2 CAN slots (pyAgxArm): [thumb_tip, thumb_base, index, middle, ring, pinky], 0~100.
Default mapping thumb_rot->thumb_base (slot 1), thumb_flex->thumb_tip (slot 0); --swap-thumb swaps them (decide by watching the real hand).

Prerequisite: the arm is in CAN command control mode (real/piper/piper_arm.py --can-ctrl), otherwise the arm does not forward.
Safety: after --hold seconds without a new command sending stops (the hand keeps its last position, no refresh); the hand opens on Ctrl-C.
Usage:
  python real/piper/revo2_udp_bridge.py [--rate 50] [--swap-thumb] [--no-open-on-exit]
"""
from __future__ import annotations

import argparse
import os
import socket
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import real_config as cfg  # noqa: E402   site configuration (CAN interface, UDP ports)
from revo2_can import Revo2Hand  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default=cfg.CAN_FOLLOWER)
    ap.add_argument("--in-port", type=int, default=cfg.UDP_HAND_CMD)
    ap.add_argument("--fb-port", type=int, default=cfg.UDP_HAND_FB)
    ap.add_argument("--rate", type=float, default=50.0, help="upper limit of the CAN send rate, Hz")
    ap.add_argument("--hold", type=float, default=0.5, help="stop sending after this long without a new command (s)")
    ap.add_argument("--swap-thumb", action="store_true", help="thumb_rot->thumb_tip, thumb_flex->thumb_base")
    ap.add_argument("--no-open-on-exit", action="store_true")
    ap.add_argument("--max", type=float, default=100.0, help="position upper limit (0~100), can be lowered for debugging")
    a = ap.parse_args()

    # quest order -> CAN slots
    order = [1, 0, 2, 3, 4, 5] if not a.swap_thumb else [0, 1, 2, 3, 4, 5]
    hand = Revo2Hand(a.can)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", a.in_port)); rx.settimeout(0.02)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    last_cmd = None; t_cmd = 0.0; t_send = 0.0; t_fb = 0.0; t_log = 0.0; n_rx = n_tx = 0
    print(f"[bridge] listening udp:{a.in_port}, feedback -> udp:{a.fb_port}, map quest->can slots {order}")
    try:
        while True:
            try:
                buf, _ = rx.recvfrom(64)
                if len(buf) >= 24:
                    f = np.array(struct.unpack("6f", buf[:24]), dtype=np.float64)
                    f = np.clip(np.nan_to_num(f), 0.0, 1.0)
                    can6 = [0.0] * 6
                    for qi, slot in enumerate(order):
                        can6[slot] = float(f[qi]) * a.max
                    last_cmd = can6; t_cmd = time.time(); n_rx += 1
            except socket.timeout:
                pass
            now = time.time()
            if last_cmd is not None and now - t_cmd < a.hold and now - t_send >= 1.0 / a.rate:
                hand.set_positions(last_cmd); t_send = now; n_tx += 1
            if now - t_fb >= 0.05:
                s = hand.get_state()
                pos = np.zeros(6); vel = np.zeros(6)
                for qi, slot in enumerate(order):
                    pos[qi] = s.pos[slot] / 100.0
                    vel[qi] = s.spd[slot] / 100.0
                tx.sendto(struct.pack("12f", *pos, *vel), ("127.0.0.1", a.fb_port)); t_fb = now
            if now - t_log >= 5.0:
                print(f"[bridge] rx {n_rx} tx {n_tx} hand_alive={hand.alive()} pos={hand.get_state().pos}", flush=True)
                t_log = now
    except KeyboardInterrupt:
        pass
    finally:
        if not a.no_open_on_exit:
            hand.open_all()
        hand.close()
        print(f"[bridge] exit rx {n_rx} tx {n_tx}")


if __name__ == "__main__":
    main()
