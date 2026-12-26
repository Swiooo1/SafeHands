"""Quest wrist pose -> real PiPER arm bridge (2026-11-13): receives end-effector targets (UDP_ARM_CMD, default 5021) from a teleoperation front end, passes them through the safety layer and sends them
with the firmware end-pose control (EndPoseCtrl, MOVE P) or, by default, own IK + joint streaming; the measured end-effector pose is returned on UDP_ARM_FB (default 5023).
The closed-loop runner (vla_real.py), the leader-follower tool and piper_goto import IK5 / Guard / RealArm / MockArm / fk_pose from this module.

Protocol:
  UDP_ARM_CMD in:  13 x float32 [engaged, p(3) m, R(9) row-major], absolute target in the base frame
  UDP_ARM_FB out:  12 x float32 [p(3) m, R(9)], measured in the base frame (from the firmware end-pose feedback 0x2A2~0x2A4, mm/deg -> m/rotation matrix)
Firmware Euler convention (same as piper_sdk kinematics/piper_fk.py): RX=roll, RY=pitch, RZ=yaw, R = Rz(yaw) Ry(pitch) Rx(roll).

Safety layer (each item alone can stop the arm; an arm that receives no new target holds its position):
  1. engaged==0 or no new target for --hold seconds -> nothing is sent
  2. the target is clamped to --box (working box in the base frame, m)
  3. per-tick displacement <= --step-max, rotation <= --rot-max (a second limit on top of the sender's own rate limit)
  4. target further than --jump-max from the measured end-effector -> leashed (IK lagging / runaway protection)
  5. Ctrl-C / q -> stop sending, the arm holds its current pose and stays in CAN control mode (leaving the mode is done separately with piper_arm.py --standby)
  6. --dry: everything is computed and printed but nothing is sent (use it for the first bring-up)

Usage:
  python real/piper/piper_udp_bridge.py [--speed 20] [--rate 20] [--box x0,x1,y0,y1,z0,z1] [--dry]
  self-test (no hardware): ... --mock --selftest
Prerequisites: follower CAN interface UP; arm already in CAN command control mode (piper_arm.py --follower --can-ctrl)."""
from __future__ import annotations

import argparse
import math
import os
import socket
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import real_config as cfg  # noqa: E402   site configuration (CAN interface, UDP ports)


# ---------------- Euler angles <-> rotation matrix (firmware convention ZYX) ----------------
def rpy_to_R(rx: float, ry: float, rz: float) -> np.ndarray:
    """deg -> R = Rz(rz) Ry(ry) Rx(rx)"""
    r, p, y = np.radians([rx, ry, rz])
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def R_to_rpy(R: np.ndarray) -> tuple:
    """R -> (rx, ry, rz) deg, same branches as piper_fk.__MatrixToeula"""
    if R[2, 0] < -1 + 1e-4:
        return math.degrees(math.atan2(R[0, 1], R[1, 1])), 90.0, 0.0
    if R[2, 0] > 1 - 1e-4:
        return -math.degrees(math.atan2(R[0, 1], R[1, 1])), -90.0, 0.0
    p = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    y = math.atan2(R[1, 0] / math.cos(p), R[0, 0] / math.cos(p))
    r = math.atan2(R[2, 1] / math.cos(p), R[2, 2] / math.cos(p))
    return math.degrees(r), math.degrees(p), math.degrees(y)


def _ang(R: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def _slerp(R0, R1, a):
    dR = R1 @ R0.T; ang = _ang(dR)
    if ang < 1e-9: return R1.copy()
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang)); th = a * ang
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return (np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K) @ R0


def _orth(R):
    U, _, Vt = np.linalg.svd(R); return U @ Vt


# ---------------- own kinematics: same DH as the firmware (piper_sdk kinematics), joint 6 fixed ----------------
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics  # noqa: E402
_FK = C_PiperForwardKinematics()
LIM = np.array([[-2.6179, 2.6179], [0.0, 3.14], [-2.967, 0.0], [-1.745, 1.745], [-1.22, 1.22], [0.0, 2.09439]])   # lower limit of j6 is 0 (11-13: the zero was set at the cable-neutral position, hard stop at -0.5 deg)


def fk_pose(q):
    """joints rad(6) -> flange (p m, R) in the base frame, same convention as the firmware end-pose feedback (measured 11-13: |dp| 0.0 mm)"""
    v = _FK.CalFK(list(q))[-1]; return np.array(v[:3]) / 1000.0, rpy_to_R(*v[3:6])


class IK5:
    """Damped least squares: joints 1-5 solve the flange position + pointing of the tool z axis (5 constraints), joint 6 fixed (11-13: turning j6 in the negative direction jams mechanically at ~79 deg, which the firmware IK does not know).
    Limits: j2 >= 0, j3 <= 0 etc. clamped by LIM; per-tick joint step <= dq_max; residual > tol counts as failure (no update)."""
    def __init__(self, q6_fixed, dq_max_deg=3.0, tol_pos=0.012, tol_dir=0.15, w_dir=0.05, lam=1e-3, margin=0.01, dir_mode="pitch"):
        """dir_mode: "full" locks the whole direction of the tool z axis (when moving sideways the base has to turn a lot to keep the heading, awkward posture, measured j1 -46 deg on 11-13); "pitch" locks only the pitch (vertical component of the tool z axis), yaw follows the arm naturally"""
        self.q6 = float(q6_fixed); self.dq_max = math.radians(dq_max_deg); self.tol_pos, self.tol_dir, self.w_dir, self.lam, self.dir_mode = tol_pos, tol_dir, w_dir, lam, dir_mode
        self.lo = LIM[:5, 0] + margin; self.hi = LIM[:5, 1] - margin
        self.n_fail = 0

    def _res(self, q5, p_t, z_t):
        p, R = fk_pose(np.r_[q5, self.q6])
        d = (R[:, 2] - z_t) if self.dir_mode == "full" else np.array([R[2, 2] - z_t[2], 0.0, 0.0])
        return np.r_[p - p_t, self.w_dir * d], p, R

    def solve(self, p_t, z_t, q5_0, iters=12):
        q = np.clip(np.asarray(q5_0, float).copy(), self.lo, self.hi); z_t = np.asarray(z_t, float) / np.linalg.norm(z_t)
        r, p, R = self._res(q, p_t, z_t)
        for _ in range(iters):
            J = np.zeros((6, 5)); h = 1e-5
            for k in range(5):
                dq = np.zeros(5); dq[k] = h; r2, _, _ = self._res(q + dq, p_t, z_t); J[:, k] = (r2 - r) / h
            dq = -np.linalg.solve(J.T @ J + self.lam * np.eye(5), J.T @ r)
            q = np.clip(q + dq, self.lo, self.hi); r, p, R = self._res(q, p_t, z_t)
            if np.linalg.norm(r[:3]) < 1e-4 and np.linalg.norm(r[3:]) / self.w_dir < 0.01: break
        e_pos = float(np.linalg.norm(p - p_t)); e_dir = float(np.linalg.norm(R[:, 2] - z_t)) if self.dir_mode == "full" else abs(float(R[2, 2] - z_t[2]))
        ok = e_pos <= self.tol_pos and e_dir <= self.tol_dir
        step = q - np.asarray(q5_0, float); n = np.max(np.abs(step))
        if n > self.dq_max: q = np.asarray(q5_0, float) + step * self.dq_max / n          # joint step limit (go part of the way this tick, continue next tick)
        if not ok: self.n_fail += 1
        return np.r_[q, self.q6], ok, e_pos, e_dir


# ---------------- arm back end: real / mock ----------------
class RealArm:
    def __init__(self, can: str, move_mode: int, speed: int):
        from piper_arm import PiperArm
        self.arm = PiperArm(can); self.move_mode = move_mode; self.speed = int(speed)
        if not self.arm.connect():
            raise SystemExit("no arm feedback: run piper_arm.py --follower --can-ctrl first")
        t0 = time.time()                                     # right after connecting the status object still holds defaults (STANDBY); wait for the first 0x2A1 frame (pitfall found 11-13)
        while time.time() - t0 < 2.0 and not (int(self.arm.status().ctrl_mode) == 1 and all(self.arm.enabled())): time.sleep(0.05)   # the enable bits also need a refresh
        s = self.arm.status()
        if int(s.ctrl_mode) != 1:
            raise SystemExit(f"arm is not in CAN command control mode (ctrl_mode={s.ctrl_mode}): run piper_arm.py --enable --can-ctrl first")
        if not all(self.arm.enabled()):
            raise SystemExit(f"not all motors enabled {self.arm.enabled()}: run piper_arm.py --enable --can-ctrl first")
        print(f"[arm] feedback {self.arm.feedback_hz():.0f} Hz ctrl_mode={s.ctrl_mode} status={s.arm_status} enabled={self.arm.enabled()}", flush=True)

    def measured(self):
        """(p m, R) in the base frame"""
        x, y, z, rx, ry, rz = self.arm.end_pose()
        return np.array([x, y, z]) / 1000.0, rpy_to_R(rx, ry, rz)

    def fk_check(self):
        """Firmware end-pose feedback vs. FK computed by the SDK from the joint angles: a large difference means the Euler convention or the zero position disagree; print only, no blocking"""
        try:
            from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
            q = np.radians(self.arm.joint_deg()); fk = C_PiperForwardKinematics().CalFK(q)[-1]
            x, y, z, rx, ry, rz = self.arm.end_pose()
            dp = np.linalg.norm(np.array(fk[:3]) - np.array([x, y, z]))
            dR = _ang(rpy_to_R(*fk[3:6]) @ rpy_to_R(rx, ry, rz).T)
            print(f"[arm] fk check: feedback xyz {x:.1f} {y:.1f} {z:.1f} mm rpy {rx:.1f} {ry:.1f} {rz:.1f}; sdk fk xyz {fk[0]:.1f} {fk[1]:.1f} {fk[2]:.1f} rpy {fk[3]:.1f} {fk[4]:.1f} {fk[5]:.1f}; |dp| {dp:.1f} mm, dR {math.degrees(dR):.1f} deg", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[arm] fk check skipped: {e}", flush=True)

    def joints(self):
        return np.radians(self.arm.joint_deg())

    def send_q(self, q):
        """Joint target (rad 6) -> MOVE J + JointCtrl; must be sent continuously at ~200 Hz (measured 11-13: at 10-20 Hz the firmware does not execute)"""
        now = time.time()
        if now - getattr(self, "_t_fault", 0.0) > 0.5:
            self._t_fault = now; self._faults = self.arm.motor_faults()
        if getattr(self, "_faults", None):
            if now - getattr(self, "_t_fault_msg", 0.0) > 2.0: self._t_fault_msg = now; print(f"[arm] motor fault {self._faults}: not sending, power-cycle to clear the fault", flush=True)
            return
        self.arm.p.MotionCtrl_2(0x01, 0x01, self.speed, 0x00)
        self.arm.p.JointCtrl(*(int(round(math.degrees(v) * 1000)) for v in q))

    def send(self, p: np.ndarray, R: np.ndarray):
        now = time.time()
        if now - getattr(self, "_t_fault", 0.0) > 0.5:
            self._t_fault = now; self._faults = self.arm.motor_faults()
        if getattr(self, "_faults", None):
            if now - getattr(self, "_t_fault_msg", 0.0) > 2.0: self._t_fault_msg = now; print(f"[arm] motor fault {self._faults}: not sending, power-cycle to clear the fault", flush=True)
            return
        rx, ry, rz = R_to_rpy(R)
        self.arm.p.MotionCtrl_2(0x01, self.move_mode, self.speed, 0x00)
        self.arm.p.EndPoseCtrl(*(int(round(v * 1e6)) for v in p), *(int(round(v * 1e3)) for v in (rx, ry, rz)))

    def status_line(self) -> str:
        s = self.arm.status()
        return f"ctrl_mode={s.ctrl_mode} status={s.arm_status} motion={getattr(s, 'motion_status', '?')} enabled={sum(self.arm.enabled())}/6 faults={self.arm.motor_faults() or 'none'}"

    def close(self):
        self.arm.close()


class MockArm:
    """No hardware: joint-state mock arm (default posture in front of the cabinet, prehome_b, new j6 zero), measured = FK(q); Cartesian commands follow with a first-order lag, joint commands with first-order tracking. For self-tests"""
    def __init__(self, q0_deg=(0.0, 35.8, -33.7, 0.0, 60.0, 0.0)):
        self.q = np.radians(q0_deg); self.cmd = None; self.q_cmd = None; self.n = 0

    def measured(self):
        if self.q_cmd is not None: self.q = self.q + 0.5 * (self.q_cmd - self.q)
        p, R = fk_pose(self.q)
        if self.cmd is not None:
            pc, Rc = self.cmd; p = p + 0.5 * (pc - p); R = _slerp(R, Rc, 0.5); self._pR = (p, R)
        return p.copy(), R.copy()

    def joints(self): return self.q.copy()

    def fk_check(self): pass

    def send_q(self, q): self.q_cmd = np.asarray(q, float).copy(); self.n += 1

    def send(self, p, R): self.cmd = (np.asarray(p, float).copy(), np.asarray(R, float).copy()); self.n += 1

    def status_line(self): return f"mock n_sent={self.n}"

    def close(self): pass


# ---------------- safety layer ----------------
class Guard:
    def __init__(self, box, step_max, rot_max_deg, jump_max):
        self.box = np.asarray(box, float).reshape(3, 2); self.step_max = step_max; self.rot_max = math.radians(rot_max_deg); self.jump_max = jump_max
        self.last = None   # last sent (p, R)
        self.n_clip = self.n_step = self.n_jump = 0

    def reset(self, p, R): self.last = (np.asarray(p, float).copy(), np.asarray(R, float).copy())

    def filter(self, p_t, R_t, p_m, R_m):
        """Returns (p, R, ok, why). ok=False: do not send."""
        if not (np.all(np.isfinite(p_t)) and np.all(np.isfinite(R_t))): return None, None, False, "nan"
        p = np.clip(p_t, self.box[:, 0], self.box[:, 1])
        if np.any(p != p_t): self.n_clip += 1
        if self.last is None: self.reset(p_m, R_m)
        p0, R0 = self.last
        step = p - p0; n = np.linalg.norm(step)
        if n > self.step_max: p = p0 + step * self.step_max / n; self.n_step += 1
        R = _orth(R_t); a = _ang(R @ R0.T)
        if a > self.rot_max: R = _slerp(R0, R, self.rot_max / a)
        d = p - p_m; n = np.linalg.norm(d)
        if n > self.jump_max:                                   # (11-13) used to skip (the arm stuttered); now a leash: the target may lead the measured pose by at most jump_max
            self.n_jump += 1; p = p_m + d * self.jump_max / n
        self.last = (p, R); return p, R, True, ""


def parse_box(s: str):
    v = [float(x) for x in s.split(",")]
    assert len(v) == 6, "--box x0,x1,y0,y1,z0,z1"
    return np.array(v).reshape(3, 2)


# Default working box in the base frame (m): x forward (towards the cabinet), y left, z up (base mounting surface = 0). Use a conservative box for the first bring-up and widen it after measuring the cabinet position.
DEFAULT_BOX = "0.02,0.40,-0.08,0.08,0.15,0.27"          # (11-13) in-cabinet limits (flange): back wall 0.50, inner half width 0.13, height 0.28
DEFAULT_TIP_BOX = "0.48,0.11,0.03,0.26"                 # fingertip: x max, |y| max, z min, z max (2 cm from the back wall / side walls / roof, 3 cm above the floor)
TOOL_LEN = 0.15                                        # estimated flange-to-fingertip length, m (along the flange z axis)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default=cfg.CAN_FOLLOWER)
    ap.add_argument("--in-port", type=int, default=cfg.UDP_ARM_CMD); ap.add_argument("--fb-port", type=int, default=cfg.UDP_ARM_FB)
    ap.add_argument("--rate", type=float, default=20.0, help="end-effector target send rate, Hz")
    ap.add_argument("--fb-rate", type=float, default=20.0)
    ap.add_argument("--speed", type=int, default=60, help="firmware speed percentage 1~100 (11-13: 20/40 lag by 6 cm, changed to 60)")
    ap.add_argument("--move-mode", default="P", choices=["P", "L"], help="firmware MOVE mode: P point-to-point (default), L linear")
    ap.add_argument("--hold", type=float, default=0.5, help="stop sending after this long without a new target (s)")
    ap.add_argument("--box", default=DEFAULT_BOX, help="working box in the base frame, m (flange): x0,x1,y0,y1,z0,z1")
    ap.add_argument("--tip-box", default=DEFAULT_TIP_BOX, help="fingertip box, m: x_max,|y|_max,z_min,z_max (in joint mode checked on the FK of the IK solution; outside -> hold at the boundary)")
    ap.add_argument("--step-max", type=float, default=0.010, help="maximum displacement per tick, m (20 Hz x 1 cm = 20 cm/s)")
    ap.add_argument("--rot-max", type=float, default=5.0, help="maximum rotation per tick, deg")
    ap.add_argument("--jump-max", type=float, default=0.05, help="maximum distance the target may lead the measured pose, m (leash)")
    ap.add_argument("--dry", action="store_true", help="compute and print only, send nothing")
    ap.add_argument("--lock-rot", action="store_true", help="lock orientation: always send the measured orientation at engagement, follow translation only (for the first bring-up)")
    ap.add_argument("--mode", default="joint", choices=["joint", "cart"], help="joint = own IK (j6 fixed) + 200 Hz joint streaming (default, the only reliable one as of 11-13); cart = firmware EndPoseCtrl (turns j6, has stalled it twice)")
    ap.add_argument("--q6", type=float, default=None, help="fixed angle of joint 6 in joint mode, deg; default = measured at engagement")
    ap.add_argument("--dq-max", type=float, default=2.5, help="maximum joint step per tick in joint mode, deg (20 Hz x 2.5 deg = 50 deg/s limit)")
    ap.add_argument("--dir-mode", default="pitch", choices=["pitch", "full"], help="tool direction constraint in joint mode: pitch locks the pitch only (default) / full locks the whole direction")
    ap.add_argument("--resend-hz", type=float, default=200.0, help="resend rate of the last filtered target (the firmware needs ~200 Hz continuous commands, measured 11-13)")
    ap.add_argument("--mock", action="store_true", help="mock arm, no hardware")
    ap.add_argument("--selftest", action="store_true", help="together with --mock: generates its own targets and checks the safety layer")
    ap.add_argument("--log", default="", help="npz path: records target / measured / whether sent")
    a = ap.parse_args()

    speed = int(np.clip(a.speed, 1, 100)); move_mode = {"P": 0x00, "L": 0x02}[a.move_mode]
    arm = MockArm() if a.mock else RealArm(a.can, move_mode, speed)
    arm.fk_check()
    guard = Guard(parse_box(a.box), a.step_max, a.rot_max, a.jump_max)
    tb = [float(v) for v in a.tip_box.split(",")]; assert len(tb) == 4, "--tip-box x_max,|y|_max,z_min,z_max"
    def tip_ok(p_f, R_f):
        t = p_f + R_f[:, 2] * TOOL_LEN; return bool(t[0] <= tb[0] and abs(t[1]) <= tb[1] and tb[2] <= t[2] <= tb[3]), t
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", a.in_port)); rx.setblocking(False)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"[armbridge] udp in {a.in_port} fb {a.fb_port}; speed {speed}% move {a.move_mode} rate {a.rate} Hz; box {guard.box.tolist()}; "
          f"step {a.step_max * 1000:.0f} mm rot {a.rot_max} deg jump {a.jump_max * 1000:.0f} mm; tip box {tb}; {'DRY RUN' if a.dry else 'LIVE'}", flush=True)

    tgt = None; t_tgt = 0.0; engaged = 0.0; was_engaged = False; last_cmd = None; t_resend = 0.0; R_lock = None
    ik = None; last_q = None; n_ikfail = 0
    t_send = t_fb = t_log = 0.0; n_rx = n_tx = n_skip = 0
    LOG = dict(t=[], p_t=[], p_m=[], sent=[], engaged=[])
    st = None
    if a.selftest:
        st = dict(k=0, p0=None)
    t0 = time.time(); period = 1.0 / a.rate
    try:
        while True:
            if st is not None: time.sleep(period)      # self-test: fixed tick, one synthetic target per tick
            # ---- receive the latest target ----
            while True:
                try:
                    buf = rx.recv(64)
                except BlockingIOError:
                    break
                if len(buf) >= 52:
                    f = struct.unpack("13f", buf[:52]); engaged = f[0]
                    tgt = (np.array(f[1:4]), np.array(f[4:13]).reshape(3, 3)); t_tgt = time.time(); n_rx += 1
            now = time.time()
            p_m, R_m = arm.measured()
            # ---- self-test: synthetic targets ----
            if st is not None:
                if st["p0"] is None: st["p0"] = p_m.copy()
                k = st["k"]; st["k"] += 1
                if k < 40:    tgt, engaged = (st["p0"] + np.array([0.0, 0.0, 0.0]), R_m), 0.0        # not engaged: nothing may be sent
                elif k < 100: tgt, engaged = (st["p0"] + np.array([0.002 * (k - 40), 0, 0]), R_m), 1.0   # slow push along x, 2 mm per tick
                elif k < 140: tgt, engaged = (st["p0"] + np.array([5.0, 0, 0]), R_m), 1.0              # far outside the working box: must be clamped to the box edge and advance by the step limit
                elif k < 160: tgt, engaged = (p_m + np.array([0, 0.2, 0]), R_m), 1.0                   # large single-tick jump: must be caught by jump-max (after step clamping it is still within the step -> passes, see the assertions)
                elif k < 200: tgt, engaged = None, 0.0                                                   # stream interrupted: stop sending after hold
                else: break
                t_tgt = now if tgt is not None else t_tgt
            # ---- engagement edge: reset the step reference ----
            if engaged > 0.5 and not was_engaged:
                guard.reset(p_m, R_m); last_cmd = None; R_lock = R_m.copy(); print(f"[armbridge] ENGAGED at measured p={np.round(p_m, 3)}" + (" (rot locked)" if a.lock_rot else ""), flush=True)
                if a.mode == "joint":
                    qm = arm.joints(); q6 = math.radians(a.q6) if a.q6 is not None else float(qm[5])
                    ik = IK5(q6, dq_max_deg=a.dq_max, dir_mode=a.dir_mode); last_q = np.r_[np.clip(qm[:5], ik.lo, ik.hi), q6]
                    print(f"[armbridge] joint mode: q6 fixed {math.degrees(q6):.1f} deg, q_meas {np.round(np.degrees(qm), 1).tolist()}", flush=True)
                if np.any(p_m < guard.box[:, 0]) or np.any(p_m > guard.box[:, 1]):       # the arm is outside the box right now (e.g. rest posture): expand the box to include the current point instead of moving into the box on its own
                    guard.box[:, 0] = np.minimum(guard.box[:, 0], p_m - 0.005); guard.box[:, 1] = np.maximum(guard.box[:, 1], p_m + 0.005)
                    print(f"[armbridge] measured outside box -> box expanded to {np.round(guard.box, 3).tolist()}", flush=True)
            if engaged < 0.5 and was_engaged: last_cmd = None; print("[armbridge] released -> hold", flush=True)
            was_engaged = engaged > 0.5
            # ---- send ----
            sent = sent_acc if "sent_acc" in dir() else False
            if tgt is not None and engaged > 0.5 and now - t_tgt < a.hold and now - t_send >= period:
                p, R, ok, why = guard.filter(tgt[0], (R_lock if (a.lock_rot and R_lock is not None) else tgt[1]), p_m, R_m)
                if ok and a.mode == "joint":
                    q_new, ik_ok, e_pos, e_dir = ik.solve(p, R[:, 2], last_q[:5]); p_fk, R_fk = fk_pose(q_new)
                    in_box = np.all(p_fk >= guard.box[:, 0] - 0.01) and np.all(p_fk <= guard.box[:, 1] + 0.01)   # the joint-interpolated path is not a straight line, the FK must be inside the box (+1 cm)
                    t_ok, tip = tip_ok(p_fk, R_fk)
                    if not in_box or not t_ok:
                        n_ikfail += 1
                        if n_ikfail % 20 == 1: print(f"[armbridge] {'flange' if not in_box else 'tip'} outside limits: flange {np.round(p_fk, 3)} tip {np.round(tip, 3)}; hold at boundary", flush=True)
                    elif ik_ok or np.linalg.norm(p_fk - p_m) < a.jump_max + 0.03:      # solved, or just on the way because of the step limit
                        last_q = q_new; last_cmd = (p, R); n_tx += 1; sent = sent_acc = True
                    else:
                        n_ikfail += 1
                        if n_ikfail % 20 == 1: print(f"[armbridge] IK fail: pos err {e_pos * 1000:.0f} mm dir err {e_dir:.2f} at target {np.round(p, 3)}; keep last", flush=True)
                elif ok:
                    last_cmd = (p, R); n_tx += 1; sent = sent_acc = True
                else:
                    n_skip += 1
                    if n_skip % 20 == 1: print(f"[armbridge] skip: {why}", flush=True)
                t_send = now
            if last_cmd is not None and engaged > 0.5 and now - t_tgt < a.hold and now - t_resend >= 1.0 / a.resend_hz:      # resend the last target at 200 Hz
                if not a.dry: (arm.send_q(last_q) if a.mode == "joint" else arm.send(*last_cmd))
                t_resend = now
            # ---- feedback ----
            if now - t_fb >= 1.0 / a.fb_rate or st is not None:
                tx.sendto(struct.pack("12f", *p_m, *R_m.ravel()), ("127.0.0.1", a.fb_port)); t_fb = now
                if a.log or st is not None:
                    LOG["t"].append(now - t0); LOG["p_t"].append(np.full(3, np.nan) if tgt is None else tgt[0].copy()); LOG["p_m"].append(p_m.copy()); LOG["sent"].append(sent); LOG["engaged"].append(engaged)
                sent_acc = False
            if now - t_log >= 5.0:
                print(f"[armbridge] rx {n_rx} tx {n_tx} skip {n_skip} ikfail {n_ikfail} engaged={engaged:.0f} meas p={np.round(p_m, 3)} "
                      + (f"q_cmd={np.round(np.degrees(last_q), 1).tolist()} " if last_q is not None else "") +
                      f"tgt={'-' if tgt is None else np.round(tgt[0], 3)} clip/step/jump {guard.n_clip}/{guard.n_step}/{guard.n_jump} | {arm.status_line()}", flush=True)
                t_log = now
            time.sleep(0.001 if st is None else 0.0)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"[armbridge] exit: rx {n_rx} tx {n_tx} skip {n_skip}; arm holds its current pose (still in CAN control mode)", flush=True)
        arm.close()
        if a.log:
            np.savez_compressed(a.log, **{k: np.asarray(v) for k, v in LOG.items()}); print("[armbridge] log ->", a.log)
    if st is not None:
        sent = np.asarray(LOG["sent"]); eng = np.asarray(LOG["engaged"]); pm = np.asarray(LOG["p_m"])
        assert not sent[eng < 0.5].any(), "sent while not engaged"
        print(f"[selftest] x max {pm[:, 0].max():.4f} vs box {guard.box[0, 1]} (overshoot {(pm[:, 0].max() - guard.box[0, 1]) * 1000:.1f} mm)")
        assert pm[:, 0].max() <= guard.box[0, 1] + (0.012 if a.mode == "joint" else 1e-6), "outside the working box"
        mx = np.linalg.norm(np.diff(pm, axis=0), axis=1).max(); print(f"[selftest] max measured step {mx * 1000:.1f} mm (target step limit {a.step_max * 1000:.0f} mm)")
        assert mx <= a.step_max * (1.6 if a.mode == "joint" else 1.0) + 1e-6, "per-tick displacement over the limit"   # joint mode: the Cartesian path of joint interpolation is not straight, allow 1.6x
        assert guard.n_clip > 0 and guard.n_step > 0, "box clamp / step limit never triggered"
        print(f"[selftest] OK: sent {sent.sum()} ticks, x max {pm[:, 0].max():.3f} (box {guard.box[0, 1]}), max step {np.linalg.norm(np.diff(pm, axis=0), axis=1).max() * 1000:.1f} mm, clip {guard.n_clip} step {guard.n_step} jump {guard.n_jump}")


if __name__ == "__main__":
    main()
