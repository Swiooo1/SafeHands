"""Slow joint-space move of the PiPER (2026-11-13): interpolates the arm from the current joint angles to target joint angles (MOVE J, low speed percentage); used to reach the start posture before teleoperation or a closed-loop run.

Why it is needed: the rest posture is folded onto the lower limit of joint 2; translating from there with end-pose control has no firmware IK solution (TARGET_POS_EXCEEDS_LIMIT, measured 11-13),
so the arm must first unfold in joint space to a posture with margin before being taken over.

Safety:
  --dry only prints the trajectory (per-step joint angles, flange FK, estimated fingertip position, whether it sweeps through the cabinet bounding box) and sends nothing; dry is the default, add --go to really send
  per-step joint increment <= --dq-max (deg), the whole move takes --sec seconds; if the status code becomes non-NORMAL while sending, sending stops immediately (the arm holds in place); Ctrl-C stops sending
  the target is clamped to the SDK joint limits (j6 +-120 deg)
Posture table (deg):
  home   converted from the simulation HOME_V4 (safehands/sim/cavity_press_env.py): flange 190 mm in front of the base, 252 mm high, tool tilted forward; j6 clamped to 119 deg
  rest   folded rest posture measured on 11-13
Usage:
  python real/piper/piper_goto.py --pose home            # only show the trajectory
  python real/piper/piper_goto.py --pose home --go       # really send (clear the space around the arm!)
  python real/piper/piper_goto.py --q -1,55,-24,-8,-6,119 --go --sec 10 --speed 10
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import real_config as cfg  # noqa: E402   site configuration (CAN interface)
from piper_arm import PiperArm  # noqa: E402
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics  # noqa: E402
from piper_udp_bridge import rpy_to_R  # noqa: E402

LIM = np.array([[-2.6179, 2.6179], [0, 3.14], [-2.967, 0], [-1.745, 1.745], [-1.22, 1.22], [0.0, 2.09439]])   # lower limit of j6 is 0: on 11-13 the cable-neutral position was set as the firmware zero, there is a hard stop at -0.5 deg
POSES_DEG = {
    "home": [-1.1, 55.4, -23.7, -8.0, -6.4, 44.3],       # simulation HOME_V4 (j6 122.3 deg in the old convention - 78.0 zero offset = 44.3 deg): flange (0.19, 0, 0.25), the fingertips are already 15 cm inside the cabinet mouth
    "rest": [-11.4, -2.5, 0.3, 13.2, 31.3, 0.0],
    "prehome_down": [0.0, 45.4, -40.0, 0.0, 69.9, 0.0],    # flange (0.11, 0, 0.29), tool pointing straight down, fingertip x~0.16: the whole hand is in front of the cabinet (front edge 0.175); j5 is near its limit
    "prehome_fwd45": [-1.1, 31.0, -40.2, 1.0, 59.2, 0.0],
    "prehome_b": [0.0, 35.8, -33.7, 0.0, 60.0, 0.0],       # posture in front of the cabinet chosen on 11-13: flange (0.09, 0, 0.28), tool tilted 30 deg below forward, fingertip (0.174, 0, 0.152) just at the middle of the cabinet-mouth plane
    "zero": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],                 # (11-13) the firmware zero of joint 6 was set at the cable-neutral position (previous reading 78 deg); all six joints at zero = zero position
}
TOOL_LEN = 0.15      # estimated flange-to-fingertip length, m (Revo2 + flange plate), along the flange z axis
CAB = dict(x0=0.175, x1=0.52, y=0.16, z1=0.31)   # cabinet bounding box (base frame, m): front edge 0.175, back wall ~0.50 + plate thickness, half width 0.16, top of the roof ~0.31
fk = C_PiperForwardKinematics()


def flange(q_rad):
    p = fk.CalFK(list(q_rad))[-1]; return np.array(p[:3]) / 1000.0, rpy_to_R(*p[3:6])


def tip(q_rad):
    p, R = flange(q_rad); return p + R[:, 2] * TOOL_LEN


def in_cab(pt):
    return CAB["x0"] <= pt[0] <= CAB["x1"] and abs(pt[1]) <= CAB["y"] and 0.0 <= pt[2] <= CAB["z1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default=cfg.CAN_FOLLOWER); ap.add_argument("--pose", choices=sorted(POSES_DEG)); ap.add_argument("--q", help="target joint angles in deg, comma separated")
    ap.add_argument("--sec", type=float, default=8.0); ap.add_argument("--rate", type=float, default=20.0); ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--dq-max", type=float, default=1.5, help="maximum joint increment per step, deg"); ap.add_argument("--go", action="store_true", help="really send; without it only print")
    ap.add_argument("--waypoints", type=int, default=2, help="number of waypoint segments; within a segment the same target is re-sent at --rate until reached (tol), then the next one. 0 = old step-wise streamed interpolation (measured: changing the target at 20 Hz makes the arm crawl)")
    ap.add_argument("--tol", type=float, default=1.0, help="arrival tolerance, deg"); ap.add_argument("--wp-timeout", type=float, default=20.0, help="maximum wait per segment, s")
    ap.add_argument("--keep-j6", action="store_true", help="use the currently measured value of joint 6 instead of the value in the posture table (11-13: j6 had a hard stop at 77.5 deg and is kept fixed during teleoperation)")
    a = ap.parse_args()
    assert a.pose or a.q, "give --pose or --q"
    qt = np.radians(POSES_DEG[a.pose] if a.pose else [float(x) for x in a.q.split(",")])
    qt_c = np.clip(qt, LIM[:, 0] + 0.01, LIM[:, 1] - 0.01)
    if np.any(qt_c != qt): print("[goto] target clamped to the limits:", np.round(np.degrees(qt), 1).tolist(), "->", np.round(np.degrees(qt_c), 1).tolist()); qt = qt_c

    arm = PiperArm(a.can)
    if not arm.connect(): raise SystemExit("no arm feedback")
    t_ = time.time()                                                 # right after connecting, status / enable hold defaults; wait for the first 0x2A1/0x2A6 frame (same pitfall as in the arm bridge)
    while time.time() - t_ < 2.0 and not (int(arm.status().ctrl_mode) == 1 and all(arm.enabled())): time.sleep(0.05)
    time.sleep(0.3); q0 = np.radians(arm.joint_deg()); s = arm.status()      # wait another 0.3 s, the first joint reading may still be the default 0
    if a.keep_j6: qt[5] = q0[5]; print(f"[goto] --keep-j6: joint 6 kept at {math.degrees(q0[5]):.1f} deg")
    print(f"[goto] now deg {np.round(np.degrees(q0), 1).tolist()} ctrl_mode={s.ctrl_mode} status={s.arm_status} enabled={arm.enabled()}")
    n = max(int(a.sec * a.rate), 2); path = [q0 + (qt - q0) * (0.5 - 0.5 * math.cos(math.pi * k / (n - 1))) for k in range(n)]   # cosine acceleration / deceleration
    dq = np.degrees(np.max(np.abs(np.diff(np.array(path), axis=0)), axis=0))
    pf0, _ = flange(q0); pf1, R1 = flange(qt)
    print(f"[goto] target deg {np.round(np.degrees(qt), 1).tolist()}; flange {np.round(pf0, 3).tolist()} -> {np.round(pf1, 3).tolist()} m; tool z-axis at target {np.round(R1[:, 2], 2).tolist()}")
    print(f"[goto] {n} steps over {a.sec}s, max per-step joint delta {np.round(dq, 2).tolist()} deg (limit {a.dq_max})")
    hits = [k for k, q in enumerate(path) if in_cab(tip(q)) or in_cab(flange(q)[0])]
    zmin = min(min(tip(q)[2], flange(q)[0][2]) for q in path); xmax = max(tip(q)[0] for q in path)
    print(f"[goto] path check: tip/flange lowest z {zmin * 1000:.0f} mm, tip max x {xmax * 1000:.0f} mm, steps inside cabinet box {len(hits)}/{n}" + (f" (first at step {hits[0]})" if hits else ""))
    for k in (0, n // 4, n // 2, 3 * n // 4, n - 1):
        print(f"   step {k:3d} q {np.round(np.degrees(path[k]), 1).tolist()} flange {np.round(flange(path[k])[0], 3).tolist()} tip {np.round(tip(path[k]), 3).tolist()}")
    if np.any(dq > a.dq_max): raise SystemExit("[goto] per-step increment over the limit, increase --sec")
    if not a.go: print("[goto] DRY (nothing sent). Check the trajectory, clear the space around the arm, then add --go"); arm.close(); return
    if int(s.ctrl_mode) != 1 or not all(arm.enabled()): raise SystemExit("arm is not in CAN control mode or not enabled: run piper_arm.py --enable --can-ctrl first")
    if arm.motor_faults(): raise SystemExit(f"motor fault {arm.motor_faults()}: remove the mechanical jam and power-cycle first")
    # MotionCtrl_1(0x02) "resume" is not sent: on 11-13 the motors lost enable after it; streaming the joint target at 200 Hz overrides the failed state anyway
    print("[goto] GO", flush=True); t0 = time.time(); period = 1.0 / a.rate
    try:
      if a.waypoints > 0:                                              # waypoint mode: the same target is re-sent and the firmware plans by itself; the next segment is sent after arrival
        wps = [np.clip(q0 + (qt - q0) * (k / a.waypoints), LIM[:, 0] + 0.01, LIM[:, 1] - 0.01) for k in range(1, a.waypoints + 1)]   # the current posture may be slightly out of range (j2<0 / j3>0); the firmware rejects out-of-range targets outright (REACH_TARGET_POS_FAILED, 11-13)
        for wi, wp in enumerate(wps):
            tw = time.time(); last_move = tw; q_prev = np.radians(arm.joint_deg())
            print(f"[goto] waypoint {wi + 1}/{len(wps)} target deg {np.round(np.degrees(wp), 1).tolist()}", flush=True)
            while True:
                arm.p.MotionCtrl_2(0x01, 0x01, int(np.clip(a.speed, 1, 100)), 0x00)
                arm.p.JointCtrl(*(int(round(math.degrees(v) * 1000)) for v in wp))
                time.sleep(0.005)                                                   # 200 Hz: at 10-20 Hz the firmware does not execute (measured 11-13)
                qm = np.radians(arm.joint_deg()); err = np.degrees(np.max(np.abs(qm - wp))); st = arm.status()
                if np.degrees(np.max(np.abs(qm - q_prev))) > 0.2: last_move = time.time(); q_prev = qm
                if int((time.time() - tw) * 200) % 200 == 0: print(f"[goto]   t={time.time() - t0:5.1f}s err {err:5.1f} deg status={st.arm_status} motion={getattr(st, 'motion_status', '?')} q {np.round(np.degrees(qm), 1).tolist()}", flush=True)
                if int(st.arm_status) != 0: raise SystemExit(f"[goto] abnormal status {st.arm_status}, sending stopped, arm holds")
                fl = arm.motor_faults()
                if fl: raise SystemExit(f"[goto] motor fault {fl}, sending stopped; usually needs a power cycle to clear (11-13: joint 6 stalled, over-current)")
                if err < a.tol: print(f"[goto]   reached (err {err:.1f} deg) in {time.time() - tw:.1f}s", flush=True); break
                if time.time() - tw > a.wp_timeout: raise SystemExit(f"[goto] waypoint {wi + 1} timeout {a.wp_timeout}s, remaining err {err:.1f} deg, sending stopped, arm holds")
                if time.time() - last_move > 6.0 and err > a.tol: raise SystemExit(f"[goto] not moving for 6 s but not arrived (err {err:.1f} deg), sending stopped, arm holds")
        time.sleep(0.5); print(f"[goto] done; q_meas {np.round(arm.joint_deg(), 1).tolist()} target {np.round(np.degrees(qt), 1).tolist()}; end_pose {np.round(arm.end_pose(), 1).tolist()}")
      else:
          for k, q in enumerate(path):
              arm.p.MotionCtrl_2(0x01, 0x01, int(np.clip(a.speed, 1, 100)), 0x00)
              arm.p.JointCtrl(*(int(round(math.degrees(v) * 1000)) for v in q))
              if k % int(a.rate) == 0:
                  st = arm.status(); print(f"[goto] t={time.time() - t0:4.1f}s step {k}/{n} status={st.arm_status} motion={getattr(st, 'motion_status', '?')} q_meas {np.round(arm.joint_deg(), 1).tolist()}", flush=True)
                  if int(st.arm_status) != 0: raise SystemExit(f"[goto] abnormal status {st.arm_status}, sending stopped, arm holds")
              time.sleep(max(0.0, t0 + (k + 1) * period - time.time()))
          time.sleep(1.0); print(f"[goto] done; q_meas {np.round(arm.joint_deg(), 1).tolist()} target {np.round(np.degrees(qt), 1).tolist()}; end_pose {np.round(arm.end_pose(), 1).tolist()}")
    except KeyboardInterrupt:
        print("[goto] Ctrl-C: sending stopped, arm holds its current pose")
    finally:
        arm.close()


if __name__ == "__main__":
    main()
