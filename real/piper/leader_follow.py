"""PC relay between a PiPER leader and follower arm (2026-11-13): the leader is on HB_CAN_LEADER (default can1; standby, not enabled, dragged by hand), the follower on HB_CAN_FOLLOWER (default can0; enabled, CAN control).
Reads the leader joint angles at 200 Hz -> adds the zero offset to joint 6 and clamps to the usable range of the follower -> joint limits -> rate limit -> FK of the follower target is checked against the flange box / fingertip box -> JointCtrl to the follower at 200 Hz.

Safety:
  alignment phase: at start-up the follower catches up with the leader slowly at <= --align-dps deg/s and enters following only within --align-tol deg (no jump at the start)
  following phase: every joint <= --max-dps deg/s; when the FK of the target leaves a box (flange box --box, fingertip box --tip-box) the follower stops at the boundary; stops on any motor fault; q + Enter stops (follower holds)
  --dry only reads the leader, computes the target and prints; nothing is sent to the follower
Usage:
  python real/piper/leader_follow.py --dry
  python real/piper/leader_follow.py --go [--max-dps 60] [--box ...] [--tip-box ...]
Prerequisites: follower in piper_arm.py --enable --can-ctrl; leader kept in standby and not enabled (can be dragged)."""
from __future__ import annotations

import argparse
import math
import os
import select
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import real_config as cfg  # noqa: E402   site configuration (CAN interfaces, UDP ports)
from piper_arm import PiperArm  # noqa: E402
from piper_udp_bridge import LIM, fk_pose, parse_box, DEFAULT_BOX, DEFAULT_TIP_BOX, TOOL_LEN  # noqa: E402
import socket, struct  # noqa: E402

# Preset hand postures (Revo2 fractions [thumb_rot, thumb_flex, index, middle, ring, little]): open = approach posture of the simulation; grasp_* were initialised on 11-13 from the carry phase of the simulated demonstrations and tuned on the real hand
POSTURES = {
    "open":  [0.85, 0.00, 0.10, 0.20, 0.95, 0.95],
    "grasp1": None, "grasp2": None, "grasp3": None,     # filled in main from --grasp; the three pieces share a 6x6 cm footprint, so one posture with three tightness levels
}


class HandUDP:
    """Sends six fractions through revo2_udp_bridge (UDP_HAND_CMD); 1 s linear transition"""
    def __init__(self):
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.cur = np.array(POSTURES["open"], float); self.src = self.cur.copy(); self.dst = self.cur.copy(); self.t0 = 0.0; self.dur = 1.0
    def goto(self, frac, dur=1.0): self.src = self.cur.copy(); self.dst = np.clip(np.asarray(frac, float), 0, 1); self.t0 = time.time(); self.dur = max(dur, 0.05)
    def tick(self):
        a = min(1.0, (time.time() - self.t0) / self.dur); self.cur = self.src + (self.dst - self.src) * a
        self.tx.sendto(struct.pack("6f", *self.cur), ("127.0.0.1", cfg.UDP_HAND_CMD))


class MouseTrigger:
    """Exclusive read of one USB mouse (evdev): left button = toggle grasp/open, right button = cycle the tightness level, middle button = next slot. Device path like /dev/input/by-id/usb-...-event-mouse; read permission is needed (udev rule or chmod)."""
    def __init__(self, path, kbd_path=""):
        import evdev, threading
        self.ev = evdev; self.q = []; self.devs = []
        for pth in [path] + ([x for x in kbd_path.split(",") if x] if kbd_path else []):      # several extra devices, comma separated
            d = evdev.InputDevice(pth)
            try: d.grab()
            except Exception as ex: print(f"[lf] mouse: grab {pth} failed: {ex}", flush=True)
            self.devs.append(d); threading.Thread(target=self._run, args=(d,), daemon=True).start()
    def _run(self, dev):
        E = self.ev.ecodes
        MAP = {E.BTN_LEFT: "toggle", E.BTN_RIGHT: "level", E.BTN_MIDDLE: "slot", E.BTN_SIDE: "rec", E.BTN_EXTRA: "bad",
               E.BTN_BACK: "rec", E.BTN_FORWARD: "bad", E.KEY_BACK: "rec", E.KEY_FORWARD: "bad"}     # the side buttons have different codes on different mice / interfaces
        for e in dev.read_loop():
            if e.type == E.EV_KEY and e.value == 1:
                if e.code in MAP: self.q.append(MAP[e.code])
                else: print(f"[lf] mouse: unmapped key code {e.code} ({E.KEY.get(e.code, E.BTN.get(e.code, '?'))}) from {dev.path}", flush=True)
            elif e.type == E.EV_REL and e.code == E.REL_WHEEL and e.value != 0:
                self.q.append("piece+" if e.value > 0 else "piece-")                 # wheel: switch the piece
    def poll(self):
        out, self.q = self.q, []; return out


class TwistGesture:
    """Joint 6 of the leader reverses >= --twist-n times within --twist-win seconds, each segment >= --twist-amp deg -> trigger"""
    def __init__(self, n=3, amp_deg=15.0, win=2.5):
        self.n, self.amp, self.win = n, math.radians(amp_deg), win; self.ext = []; self.last = None; self.dir = 0; self.anchor = None
    def update(self, j6):
        now = time.time()
        if self.anchor is None: self.anchor = j6; self.last = j6; return False
        d = j6 - self.anchor
        if self.dir >= 0 and d >= self.amp: self.ext.append(now); self.dir = -1; self.anchor = j6
        elif self.dir <= 0 and d <= -self.amp: self.ext.append(now); self.dir = 1; self.anchor = j6
        elif (self.dir > 0 and j6 < self.anchor) or (self.dir < 0 and j6 > self.anchor): self.anchor = j6     # track the extremum
        self.ext = [t for t in self.ext if now - t <= self.win]
        if len(self.ext) >= self.n: self.ext = []; self.dir = 0; self.anchor = j6; return True
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leader", default=cfg.CAN_LEADER); ap.add_argument("--follower", default=cfg.CAN_FOLLOWER)
    ap.add_argument("--leader-source", default="auto", choices=["auto", "feedback", "ctrl"], help="source of the leader joint angles: feedback = 0x2A5-7 (follower configuration); ctrl = 0x155-157 command frames (leader configuration, sent only while the arm is pushed); auto = feedback if present, otherwise commands")
    ap.add_argument("--go", action="store_true"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--speed", type=int, default=100, help="firmware speed percentage of the follower (rate limiting is done by this program)")
    ap.add_argument("--max-dps", type=float, default=60.0, help="maximum joint speed in the following phase, deg/s")
    ap.add_argument("--align-dps", type=float, default=15.0); ap.add_argument("--align-tol", type=float, default=2.0)
    ap.add_argument("--j6-offset", type=float, default=None, help="follower j6 = leader j6 + offset (deg); default = difference of the two current j6 values at start-up")
    ap.add_argument("--no-j6", action="store_true", help="do not follow joint 6 (follower j6 holds)")
    ap.add_argument("--box", default="-0.05,0.40,-0.30,0.30,0.05,0.50", help="flange box outside the cabinet (m)")
    ap.add_argument("--tip-box", default="0.48,0.30,0.02,0.55", help="fingertip box outside the cabinet x_max,|y|_max,z_min,z_max")
    ap.add_argument("--cab-x", type=float, default=0.17, help="x of the cabinet-mouth plane (m): once the flange or the fingertip passes it the in-cabinet limits apply")
    ap.add_argument("--cab-box", default=DEFAULT_BOX); ap.add_argument("--cab-tip-box", default=DEFAULT_TIP_BOX)
    ap.add_argument("--rate", type=float, default=200.0)
    ap.add_argument("--hand", action="store_true", help="enable gesture grasping: twist the leader wrist 3 times -> after 3 s the hand closes to the preset posture; twist 3 times again to open (revo2_udp_bridge must be running)")
    ap.add_argument("--grasp", default="0.85,0.55,0.60,0.60,0.95,0.95", help="grasp posture fractions [rot,flex,idx,mid,ring,little] (level 2); level 1 is 0.1 looser, level 3 is 0.1 tighter")
    ap.add_argument("--twist-joint", type=int, default=6, help="which joint is twisted (1~6); 11-13: the j6 reading of the leader was frozen, use 4 = forearm rotation"); ap.add_argument("--twist-n", type=int, default=3); ap.add_argument("--twist-amp", type=float, default=15.0); ap.add_argument("--twist-win", type=float, default=2.5)
    ap.add_argument("--countdown", type=float, default=3.0); ap.add_argument("--close-sec", type=float, default=1.2)
    ap.add_argument("--mouse", default="", help="trigger with a mouse: device path (/dev/input/by-id/...-event-mouse); left button grasp/open, right button level, middle button next slot, wheel piece, back side button = start/stop recording, forward side button = mark the episode as bad")
    ap.add_argument("--rec-port", type=int, default=cfg.UDP_REC_CTRL, help="UDP control port of record_real.py; 0 = off")
    ap.add_argument("--mouse-kbd", default="", help="other interface devices of the same receiver, comma separated (side buttons may arrive as KEY_BACK/KEY_FORWARD from the Consumer Control / keyboard interface)")
    a = ap.parse_args()
    if not a.go: a.dry = True

    L = PiperArm(a.leader); F = PiperArm(a.follower)
    L.connect(wait_feedback=1.0)
    src = a.leader_source
    if src == "auto": src = "feedback" if L.feedback_hz() > 0 else "ctrl"
    if src == "ctrl":
        print("[lf] leader configuration: using the 0x155-157 command frames as joint angles (sent only while the arm is pushed; the last frame is kept when it rests)", flush=True)
        t_ = time.time()
        while time.time() - t_ < 5.0 and L.leader_cmd_hz() <= 0: time.sleep(0.1)
        if L.leader_cmd_hz() <= 0: print("[lf] no leader command frame yet: push the leader arm", flush=True)
    elif L.feedback_hz() <= 0: raise SystemExit("no leader feedback (and not in leader configuration?)")
    read_leader = (lambda: np.radians(L.leader_cmd_deg())) if src == "ctrl" else (lambda: np.radians(L.joint_deg()))
    if not F.connect(): raise SystemExit("no follower feedback")
    time.sleep(0.5)
    t_ = time.time()
    while time.time() - t_ < 2.0 and not (int(F.status().ctrl_mode) == 1 and all(F.enabled())): time.sleep(0.05)
    sF = F.status(); print(f"[lf] follower ctrl_mode={sF.ctrl_mode} enabled={F.enabled()} faults={F.motor_faults() or 'none'}; leader ctrl_mode={L.status().ctrl_mode} enabled={L.enabled()}", flush=True)
    if not a.dry and (int(sF.ctrl_mode) != 1 or not all(F.enabled()) or F.motor_faults()): raise SystemExit("follower not ready")
    box = parse_box(a.box); tb = [float(v) for v in a.tip_box.split(",")]; cbox = parse_box(a.cab_box); ctb = [float(v) for v in a.cab_tip_box.split(",")]
    def limits_ok(p_f, tip):
        inside = p_f[0] > a.cab_x or tip[0] > a.cab_x
        B, T = (cbox, ctb) if inside else (box, tb)
        ok_f = np.all(p_f >= B[:, 0] - 0.01) and np.all(p_f <= B[:, 1] + 0.01)
        ok_t = tip[0] <= T[0] and abs(tip[1]) <= T[1] and T[2] <= tip[2] <= T[3]
        return bool(ok_f and ok_t), inside
    qL = read_leader(); qF = np.radians(F.joint_deg())
    off6 = math.radians(a.j6_offset) if a.j6_offset is not None else float(qF[5] - qL[5])
    print(f"[lf] leader q {np.round(np.degrees(qL), 1).tolist()} follower q {np.round(np.degrees(qF), 1).tolist()} j6 offset {math.degrees(off6):.1f} deg; {'DRY' if a.dry else 'LIVE'}", flush=True)
    lo, hi = LIM[:, 0] + 0.01, LIM[:, 1] - 0.01
    g2 = np.array([float(v) for v in a.grasp.split(",")]); POSTURES["grasp2"] = g2.tolist()
    POSTURES["grasp1"] = np.clip(g2 - np.array([0, 0.1, 0.1, 0.1, 0, 0]), 0, 1).tolist(); POSTURES["grasp3"] = np.clip(g2 + np.array([0, 0.1, 0.1, 0.1, 0, 0]), 0, 1).tolist()
    hand = HandUDP() if a.hand else None; gest = TwistGesture(a.twist_n, a.twist_amp, a.twist_win); level = 2; closed = False; t_fire = None; j6_hold = None
    mouse = MouseTrigger(a.mouse, a.mouse_kbd) if (a.hand and a.mouse) else None
    rec_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if a.rec_port else None; recording = False
    PIECES = [("contactor", "short piece 4.5cm"), ("circuit breaker", "medium piece 7cm"), ("relay", "tall piece 10cm")]; SLOTS = [("at the near end", "near"), ("in the middle", "middle"), ("at the far end", "far")]
    piece_i, slot_i = 2, 0
    def announce():
        shape, sdesc = PIECES[piece_i]; where, wdesc = SLOTS[slot_i]; instr = f"pick up the {shape} and place it {where}"
        rec(f"meta shape={shape}"); rec(f"meta slot={where}"); rec(f"meta instr={instr}"); print(f"[lf] task -> {sdesc} ({shape}) -> {wdesc}: '{instr}'  grasp level {level}", flush=True)
    def rec(msg):
        if rec_tx is not None: rec_tx.sendto(msg.encode(), ("127.0.0.1", a.rec_port))
    if mouse: print(f"[lf] mouse trigger ON: {a.mouse} (left=grasp/open, right=level, wheel=piece, middle=slot, side=record, extra=BAD)", flush=True); announce()
    if hand: hand.goto(POSTURES["open"], 1.0); print(f"[lf] hand gesture ON: twist joint {a.twist_joint} x{a.twist_n} (>= {a.twist_amp} deg each within {a.twist_win}s) -> {a.countdown}s -> grasp level {level} {POSTURES['grasp2']}; keys: 1/2/3 level, o open, c close now", flush=True)
    cmd = qF.copy(); aligned = False; period = 1.0 / a.rate; t0 = time.time(); t_log = 0.0; n = 0; n_hold = 0
    try:
        while True:
            tk = time.time()
            qL = read_leader()
            if hand is not None:
                tj = a.twist_joint - 1
                if mouse is not None:
                    for ev in mouse.poll():
                        if ev == "toggle":
                            if closed: hand.goto(POSTURES["open"], a.close_sec); closed = False; print("[lf] mouse: hand OPEN", flush=True); rec("mark open")
                            else: hand.goto(POSTURES[f"grasp{level}"], a.close_sec); closed = True; print(f"[lf] mouse: hand GRASP L{level} {POSTURES[f'grasp{level}']}", flush=True); rec(f"mark grasp L{level}")
                        elif ev == "rec": recording = not recording; rec("r"); print(f"[lf] mouse side: recording {'START' if recording else 'STOP'} -> record_real", flush=True)
                        elif ev in ("piece+", "piece-"):
                            if not recording: piece_i = (piece_i + (1 if ev == "piece+" else -1)) % 3; level = 2; announce()   # 2026-11-16: the three pieces share the 6x6 footprint, always level 2 (the former piece_i+1 gave the relay level 3, inconsistent with the data already recorded)
                            else: print("[lf] recording: piece not switched", flush=True)
                        elif ev == "slot":
                            if not recording: slot_i = (slot_i + 1) % 3; announce()
                            else: print("[lf] recording: slot not switched", flush=True)
                        elif ev == "bad": rec("mark BAD"); print("[lf] mouse extra: mark BAD (episode marked bad)", flush=True)
                        elif ev == "level": level = level % 3 + 1; print(f"[lf] mouse: grasp level -> {level}", flush=True); (hand.goto(POSTURES[f"grasp{level}"], 0.5) if closed else None)
                        elif ev == "stop": print("[lf] mouse middle: stop, follower holds", flush=True); raise KeyboardInterrupt
                elif gest.update(float(qL[tj])) and t_fire is None:
                    t_fire = time.time() + a.countdown; j6_hold = cmd[tj]; print(f"[lf] twist x{a.twist_n} on joint {a.twist_joint} detected -> {'OPEN' if closed else 'GRASP L' + str(level)} in {a.countdown:.0f}s (joint {a.twist_joint} frozen)", flush=True)
                if t_fire is not None and time.time() >= t_fire:
                    if closed: hand.goto(POSTURES["open"], a.close_sec); closed = False; print("[lf] hand OPEN", flush=True)
                    else: hand.goto(POSTURES[f"grasp{level}"], a.close_sec); closed = True; print(f"[lf] hand GRASP level {level} {POSTURES[f'grasp{level}']}", flush=True)
                    t_fire = None; t_unfreeze = time.time() + a.close_sec + 0.5
                if j6_hold is not None and t_fire is None and time.time() >= locals().get("t_unfreeze", 0): j6_hold = None
                hand.tick()
            if src == "ctrl" and L.leader_cmd_hz() <= 0 and not np.any(np.abs(qL) > 1e-6):     # leader configuration and no command frame received yet: the SDK default is all zeros and must not be used as a target (on 11-14 this aligned the follower to all zeros)
                if n % 400 == 0: print("[lf] waiting for leader command frames (push the leader arm); follower holds", flush=True)
                n += 1; time.sleep(period); continue
            tgt = qL.copy(); tgt[5] = cmd[5] if a.no_j6 else qL[5] + off6
            if j6_hold is not None: tgt[a.twist_joint - 1] = j6_hold                                   # the gesture joint is frozen during the countdown / while the hand closes
            tgt = np.clip(tgt, lo, hi)
            dps = a.align_dps if not aligned else a.max_dps
            step = np.clip(tgt - cmd, -math.radians(dps) * period, math.radians(dps) * period); cand = cmd + step
            p_f, R_f = fk_pose(cand); tip = p_f + R_f[:, 2] * TOOL_LEN
            ok_lim, inside = limits_ok(p_f, tip)
            if ok_lim: cmd = cand
            else: n_hold += 1
            err = np.degrees(np.max(np.abs(tgt - cmd)))
            if not aligned and err < a.align_tol: aligned = True; print(f"[lf] aligned (err {err:.1f} deg) -> following at {a.max_dps} deg/s", flush=True)
            if not a.dry:
                F.p.MotionCtrl_2(0x01, 0x01, int(np.clip(a.speed, 1, 100)), 0x00)
                F.p.JointCtrl(*(int(round(math.degrees(v) * 1000)) for v in cmd))
            n += 1
            if tk - t_log >= 1.0:
                t_log = tk; qF = np.radians(F.joint_deg()); fl = F.motor_faults()
                print(f"[lf] t={tk - t0:5.1f}s {'ALIGN' if not aligned else 'FOLLOW'} leader {np.round(np.degrees(qL), 1).tolist()} cmd {np.round(np.degrees(cmd), 1).tolist()} follower {np.round(np.degrees(qF), 1).tolist()} err {err:4.1f} flange {np.round(p_f, 3).tolist()} {'IN-CAB' if inside else 'out'} hold {n_hold} faults {fl or 'none'}", flush=True)
                if fl: print("[lf] motor fault, sending stopped, follower holds", flush=True); break
            if select.select([sys.stdin], [], [], 0)[0]:
                k = sys.stdin.readline().strip()[:1]
                if k == "q": print("[lf] q: stop, follower holds", flush=True); break
                if hand is not None:
                    if k in "123": level = int(k); print(f"[lf] grasp level -> {level} {POSTURES[f'grasp{level}']}", flush=True)
                    elif k == "o": hand.goto(POSTURES["open"], a.close_sec); closed = False; print("[lf] hand OPEN (key)", flush=True)
                    elif k == "c": hand.goto(POSTURES[f"grasp{level}"], a.close_sec); closed = True; print(f"[lf] hand GRASP L{level} (key)", flush=True)
            time.sleep(max(0.0, tk + period - time.time()))
    except KeyboardInterrupt:
        print("[lf] Ctrl-C: stop, follower holds", flush=True)
    finally:
        L.close(); F.close(); print(f"[lf] exit after {n} ticks, holds {n_hold}", flush=True)


if __name__ == "__main__":
    main()
