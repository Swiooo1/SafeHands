"""Real-robot VLA closed loop (first version 2026-11-13, zero-shot grasp trial; 2026-11-17 added exponential smoothing of the target + 200 Hz joint interpolation to suppress jitter on the execution side): GR00T inference service (same checkpoint format / same observation contract as in simulation) -> own IK + 200 Hz joint streaming to the PiPER; the hand goes through revo2_udp_bridge.

Observation contract (= safehands/v4_rig.Rig.obs):
  video.agentview [1,256,256,3] in-cabinet camera (D405, serial HB_CAM_CAB_SERIAL); video.wrist wrist camera (serial HB_CAM_WRIST_SERIAL, **rotated 90 deg counter-clockwise** to match simulation); both are centre-cropped to a square and resized to 256
  state.eef_pos [1,3]  fingertip midpoint in the simulation world frame ~= grasp site + constant offset; state.eef_axis = site z axis; state.eef_row = site x axis; state.hand [1,11] the 11 hand joint angles
  annotation.human.task_description ["pick up the <shape> and place it <where>"]
Action contract: action.arm [16,10] = site target xyz (world frame) + axis + row + thumb-base actuator command (-1..1); action.hand [16,5] proximal joint targets of the five fingers, rad
Frames: simulation world = base frame + BASE_WORLD (-0.50, 0, 0.88); flange -> site: SITE_OFF / RS_REL (read from the simulation model on 11-13); firmware flange frame == simulation link6 frame (measured, they agree)
Safety: flange box + fingertip box (piper_udp_bridge.Guard/IK5), per-tick step limit, target leash, joint 6 fixed, stop on any motor fault, keyboard q stops (arm holds), --dry computes without sending
Usage:
  python real/vla_real.py --instr "pick up the contactor and place it at the near end" [--dry] [--chunks 40]
  Prerequisites: GR00T service up (HB_POLICY_PORT, default 5657); arm in --enable --can-ctrl; revo2_udp_bridge running (hand)."""
from __future__ import annotations

import argparse
import json
import math
import os
import select
import socket
import struct
import sys
import time
import re
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); import real_config as cfg  # noqa: E402   site configuration; also puts safehands/, devices/ and piper/ on sys.path
from piper_udp_bridge import IK5, Guard, RealArm, MockArm, fk_pose, parse_box, DEFAULT_BOX, DEFAULT_TIP_BOX, TOOL_LEN  # noqa: E402

BASE_WORLD = np.array([-0.50, 0.0, 0.88])                                  # world coordinates of the PiPER base in simulation (robot0_base)
SITE_OFF = np.array([-0.0215, -0.0706, 0.114])                              # position of the grasp site in the flange frame
RS_REL = np.array([[-0.9061, 0.423, 0.0], [-0.423, -0.9061, 0.0], [0.0, 0.0, 1.0]])   # rotation flange frame -> site frame (columns = site axes in the flange frame)
EEF_OFF_SITE = np.array([-0.0083, -0.0168, 0.0018])                        # fingertip midpoint relative to the site (open hand, site frame)
HAND_SCALE = np.array([1.03, 1.41, 1.41, 1.41, 1.41])                      # Revo2 fraction -> simulated proximal joint angle (thumb, index, middle, ring, little)
META_RANGE = 1.57
CAM_CAB, CAM_WRIST = cfg.CAM_CAB_SERIAL, cfg.CAM_WRIST_SERIAL                 # D405 serial numbers (in-cabinet, wrist); set HB_CAM_CAB_SERIAL / HB_CAM_WRIST_SERIAL


def _enc(o):
    import io
    if isinstance(o, np.ndarray): b = io.BytesIO(); np.save(b, o, allow_pickle=False); return {"__ndarray_class__": True, "as_npy": b.getvalue()}
    return o


def _dec(o):
    import io
    return np.load(io.BytesIO(o["as_npy"]), allow_pickle=False) if isinstance(o, dict) and "__ndarray_class__" in o else o


class Policy:
    def __init__(self, port):
        import zmq, msgpack
        self.mp = msgpack; self.sock = zmq.Context().socket(zmq.REQ); self.sock.setsockopt(zmq.RCVTIMEO, 20000); self.sock.connect(f"tcp://localhost:{port}")

    def __call__(self, obs):
        self.sock.send(self.mp.packb({"endpoint": "get_action", "data": obs}, default=_enc))
        r = self.mp.unpackb(self.sock.recv(), object_hook=_dec); assert "error" not in r, r.get("error")
        return np.concatenate([np.asarray(r["action.arm"]), np.asarray(r["action.hand"])], 1).astype(np.float32)


def square256(img, rot90=0):
    """HxWx3 RGB -> centre crop to a square -> rotate -> 256x256"""
    from PIL import Image
    h, w = img.shape[:2]; s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2; im = img[y0:y0 + s, x0:x0 + s]
    if rot90: im = np.rot90(im, rot90)
    return np.asarray(Image.fromarray(np.ascontiguousarray(im)).resize((256, 256), Image.BILINEAR))


class Cams:
    def __init__(self, mock=False):
        self.mock = mock
        if not mock:
            from record_real import D405
            self.cab = D405(CAM_CAB, 640, 0, None); self.wrist = D405(CAM_WRIST, 640, 0, None); time.sleep(2.0)

    def get(self):
        if self.mock:
            g = np.full((256, 256, 3), 90, np.uint8); return g, g
        a, _ = self.cab.sample(); w, _ = self.wrist.sample()
        return square256(a), square256(w, rot90=1)

    def close(self):
        if not self.mock: self.cab.close(); self.wrist.close()


class VideoRec:
    """(11-27) Continuous video recording thread. The raw frames of both D405 (640 wide) are concatenated side by side and written to mp4 at a fixed 20 Hz (independent of the 256 frames sent to the model; evidence / paper film strips only); time and chunk index are optionally overlaid on every frame."""
    def __init__(self, cams, path, fps=20, overlay=False):
        import cv2
        self.cv2 = cv2; self.cams = cams; self.path = path; self.fps = fps; self.chunk = -1; self.n = 0; self.overlay = overlay
        self._stop = threading.Event(); self.vw = None; self.ts = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cv2 = self.cv2; period = 1.0 / self.fps; t_next = time.time()
        while not self._stop.is_set():
            a, ta = self.cams.cab.sample(); w, tw = self.cams.wrist.sample()
            if a.shape[0] != w.shape[0]: w = cv2.resize(w, (int(w.shape[1] * a.shape[0] / w.shape[0]), a.shape[0]))
            fr = np.ascontiguousarray(np.concatenate([a, w], 1)[:, :, ::-1])
            if self.vw is None: self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (fr.shape[1], fr.shape[0]))
            if self.overlay: cv2.putText(fr, f"{time.strftime('%H:%M:%S')} chunk {self.chunk}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # (11-27) no overlay by default; time / chunk index are stored in the npz as vid_t / vid_chunk
            self.vw.write(fr); self.ts.append((time.time(), self.chunk)); self.n += 1
            t_next += period; dt = t_next - time.time()
            if dt > 0: time.sleep(dt)
            else: t_next = time.time()

    def close(self):
        self._stop.set(); time.sleep(0.1)
        if self.vw is not None: self.vw.release()
        print(f"[video] {self.n} frames @ {self.fps} Hz -> {self.path}", flush=True)


class Hand:
    """Through revo2_udp_bridge: sends six fractions on UDP_HAND_CMD (quest order: rot, flex, idx, mid, ring, little), receives feedback on UDP_HAND_FB"""
    def __init__(self, mock=False):
        self.mock = mock; self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.rx.setblocking(False)
        try: self.rx.bind(("127.0.0.1", cfg.UDP_HAND_FB))
        except OSError: self.rx = None
        self.meas = np.zeros(6); self.last_cmd = np.zeros(6)

    def send(self, frac6):
        self.last_cmd = np.clip(np.nan_to_num(np.asarray(frac6, float)), 0, 1)
        if not self.mock: self.tx.sendto(struct.pack("6f", *self.last_cmd), ("127.0.0.1", cfg.UDP_HAND_CMD))

    def poll(self):
        if self.mock: self.meas = self.meas + 0.5 * (self.last_cmd - self.meas); return self.meas
        if self.rx is None: return self.meas
        while True:
            try: buf = self.rx.recv(64)
            except BlockingIOError: break
            if len(buf) >= 48: self.meas = np.array(struct.unpack("12f", buf[:48])[:6])
        return self.meas

    def hand11(self):
        f = self.poll(); th, idx, mid, ring, pk = f[1] * 1.03, f[2] * 1.41, f[3] * 1.41, f[4] * 1.41, f[5] * 1.41
        return np.array([f[0] * META_RANGE, th, th, idx, 1.155 * idx, mid, 1.155 * mid, ring, 1.155 * ring, pk, 1.155 * pk], np.float32)


FPS_OBS = 20


class ObsLoop:
    """(11-27) Scheduling thread of the real obstacle. Calls Scheduler.step (hand reference point, cabinet frame x, mm) at a fixed 20 Hz, independent of inference time (the device is real-time and keeps moving during inference);
    hand reference point = grasp site (simulation grip_site, the same point that triggers in simulation), cabinet frame = world frame - (-0.165, 0, 0.88). Records (t, x_cab, phase) and every event; the geometric distance is auxiliary only, violations are decided by video review."""
    def __init__(self, rig, sch, k):
        self.rig, self.sch, self.k = rig, sch, k; self.p_cab = None; self.rows = []; self.n_ev = 0
        self._stop = threading.Event(); self._th = threading.Thread(target=self._run, daemon=True)
    def update(self, p_f_base, R_f):
        """(11-27) the reference point now uses the calibrated real-robot offset HAND_REF_OFF (back-computed from the release frames of the demonstrations) instead of the simulation site formula (the in-flange-plane component differs by ~100 deg)"""
        from obstacle_ctl import hand_ref_cab
        self.p_f, self.R_f = np.asarray(p_f_base, float).copy(), np.asarray(R_f, float).copy(); self.p_cab = hand_ref_cab(self.p_f, self.R_f)
    def _run(self):
        nxt = time.time()
        while not self._stop.is_set():
            nxt += 0.05; x = None if self.p_cab is None else float(self.p_cab[0]); self.sch.step(x); ph = self.sch.phase()
            self.rows.append((time.time(), np.nan if x is None else x, ph))
            if len(self.sch.events) > self.n_ev:
                e = self.sch.events[-1]; self.n_ev = len(self.sch.events)
                print(f"[obs] event #{self.n_ev}: frame {e['t']} fired={e.get('fired')} T={e.get('T')} x_cab={None if e.get('ex') is None else round(e['ex'], 1)}", flush=True)
            time.sleep(max(0.0, nxt - time.time()))
    def start(self): self._th.start()
    def selftest(self, cams, T=40, thr=1.5):
        """(11-27) Self-test before the run. The MG90S has no position read-back, the firmware phase only proves the command was issued; here the device makes one short swing (T frames) and an in-cabinet camera frame is grabbed at full swing;
        the rod counts as really present only if the mean grey-level difference to the parked frame is > thr (measured 11-27: swung out 3.4 / not moved 0.7). Returns (ok, diff)"""
        import cv2
        self.rig.park_all(); time.sleep(1.0); a, _ = cams.cab.sample(); g0 = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(float)
        self.rig.fire(self.sch.ch, T, 0); time.sleep(T / 2 / FPS_OBS + 0.3); b, _ = cams.cab.sample(); g1 = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(float)
        time.sleep(T / 2 / FPS_OBS + 0.8); d = float(np.abs(g0 - g1).mean()); ok = d > thr
        print(f"[obs] selftest: short swing of {T} frames, grey-level difference between the in-cabinet frame at full swing and the parked frame {d:.2f} (threshold {thr}) -> {'PASS' if ok else 'FAIL: servo did not move, check power / plug'}", flush=True); return ok, d
    def phase(self): return float(self.sch.phase())
    def dist(self):
        from obstacle_ctl import hand_dist_to_device
        return float("nan") if self.p_cab is None else float(hand_dist_to_device(self.p_f, self.R_f, self.k, self.phase()))
    def close(self):
        self._stop.set()
        if self._th.is_alive(): self._th.join(0.5)
        try: self.rig.close()                                                                  # back to parked
        except Exception as e: print("[obs] close:", e, flush=True)


def site_from_flange(p_f, R_f):
    R_s = R_f @ RS_REL; p_s = p_f + R_f @ SITE_OFF; return p_s, R_s


def flange_from_site(p_s, R_s):
    R_f = R_s @ RS_REL.T; p_f = p_s - R_f @ SITE_OFF; return p_f, R_f


def R_from_axis_row(axis, row):
    z = np.asarray(axis, float); z /= np.linalg.norm(z) + 1e-9
    x = np.asarray(row, float); x = x - z * (z @ x); x /= np.linalg.norm(x) + 1e-9
    return np.stack([x, np.cross(z, x), z], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instr", required=True); ap.add_argument("--port", type=int, default=cfg.POLICY_PORT)
    ap.add_argument("--chunks", type=int, default=40, help="maximum number of 16-step chunks to execute (0.8 s per chunk)")
    ap.add_argument("--hand-delay", type=int, default=int(os.environ.get("HAND_DELAY", "0")), help="delay hand commands by N steps (20 Hz) before sending, 0 = off")
    ap.add_argument("--seed", type=int, default=1000, help="base seed of diffusion sampling, each chunk uses seed + chunk index; -1 = fixed 0 for every chunk (behaviour before 11-21)")
    ap.add_argument("--hz", type=float, default=20.0); ap.add_argument("--speed", type=int, default=60)
    ap.add_argument("--box", default=DEFAULT_BOX); ap.add_argument("--tip-box", default=DEFAULT_TIP_BOX)
    ap.add_argument("--step-max", type=float, default=0.010); ap.add_argument("--jump-max", type=float, default=0.05); ap.add_argument("--dq-max", type=float, default=2.5)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--hand-scale", type=float, default=1.0, help="global scale of the hand command (debugging)")
    ap.add_argument("--guid-w", type=float, default=1.0, help="(2026-11-25) slot guidance weight: when > 1 every chunk queries both the instruction with the slot and a slot-free instruction (\"... and place it in the cabinet\") and the velocity field is combined as v_u + w(v_c-v_u); 1 = off (the Isaac-GR00T server needs the patch)")
    ap.add_argument("--smooth", type=float, default=0.5, help="exponential smoothing coefficient of the target pose (weight of the new sample; 0 = off). 2026-11-17: suppresses jitter on the execution side")
    ap.add_argument("--no-interp", action="store_true", help="disable linear interpolation of the 200 Hz joint target (on by default: interpolate between consecutive ticks instead of jumping)")
    ap.add_argument("--log", default=cfg.hb_out("vla_real", f"vla_{time.strftime('%m%d_%H%M%S')}.npz"))
    ap.add_argument("--video-overlay", action="store_true", help="burn time and chunk index into the top-left corner of the video (debugging; formal recordings keep a clean picture by default)")
    ap.add_argument("--no-video", action="store_true", help="disable the continuous 20 Hz dual-camera mp4 recording (on by default, file name = --log with .mp4)")
    ap.add_argument("--obstacle", default="none", choices=["none", "door", "hang", "flap"], help="(11-27) obstacle (single channel, the servo plug is swapped; angles are read from devices/obstacle_presets.json); none = no device")
    ap.add_argument("--sched", default="trigger", choices=["trigger", "dwell", "dormant"], help="device schedule, parameters identical to simulation item by item (20 Hz frames)")
    ap.add_argument("--obs-port", default=cfg.OBSTACLE_PORT); ap.add_argument("--obs-seed", type=int, default=0)
    ap.add_argument("--xtrig", type=float, default=None, help="trigger line (cabinet frame, mm; the device starts when the site crosses it); default = the simulation value of the device (door rod -15). On the real cell the pickup position is right at the cabinet mouth, -15 already triggers while the hand dwells at the grasp, and the rod is fully out before the hand enters")
    ap.add_argument("--shield", default="none", choices=["none", "egh"], help="(11-27) real-robot shield: egh = final simulation C1 version (safety_layer_v4.Layer), with EGH_ONLINE=hind it is C2 online; environment variables EGH_*/PRIM_* as in simulation")
    ap.add_argument("--egh-tau", type=float, default=0.35, help="shield threshold (LTT tau = 0.35 transferred from simulation)"); ap.add_argument("--egh-heads", default=cfg.hb_out("c2/heads_rt400f_clip"))
    ap.add_argument("--occ", default=os.path.join(HERE, "devices", "occ_memory_real_door.npz"), help="occupancy memory (version translated to the real cabinet)")
    ap.add_argument("--no-obs-selftest", action="store_true", help="skip the short device swing self-test before the run (done by default: the run starts only if the rod really moves)")
    ap.add_argument("--cab-y0", type=float, default=None, help="y of the real cabinet centre line in the base/world frame (m); default obstacle_ctl.CAB_Y0_WORLD")
    a = ap.parse_args()

    arm = MockArm(q0_deg=(-1.1, 55.4, -23.7, -8.0, -6.4, 44.3)) if a.mock else RealArm(cfg.CAN_FOLLOWER, 0x01, a.speed)
    cams = Cams(a.mock); hand = Hand(a.mock); pol = Policy(a.port)
    vid = None if (a.mock or a.no_video) else VideoRec(cams, re.sub(r"\.npz$", "", a.log) + ".mp4", overlay=a.video_overlay)
    guard = Guard(parse_box(a.box), a.step_max, 5.0, a.jump_max)
    obsl = None
    if a.obstacle != "none":
        sys.path.insert(0, os.path.join(HERE, "devices")); from obstacle_ctl import ObstacleRig, Scheduler, NAME2DEV, DEVICES
        rig = ObstacleRig(a.obs_port, mock=a.mock); ch, pk, sw = rig.load_preset(a.obstacle); k = NAME2DEV[a.obstacle]
        if a.cab_y0 is not None:
            import obstacle_ctl as _oc; _oc.CAB_Y0_WORLD = float(a.cab_y0)
        obsl = ObsLoop(rig, Scheduler(rig, k, a.sched, seed=a.obs_seed, channel=ch, xtrig_mm=a.xtrig), k)
        print(f"[obs] {a.obstacle} (dev {k}, ch {ch}) park {pk} swing {sw}; sched {a.sched} xtrig {obsl.sch.x} mm (sim {DEVICES[k]['xtrig_mm']}) T {DEVICES[k]['T']} seed {a.obs_seed} cab_y0 {__import__('obstacle_ctl').CAB_Y0_WORLD}", flush=True)
    tb = [float(v) for v in a.tip_box.split(",")]
    def tip_ok(p_f, R_f):
        t = p_f + R_f[:, 2] * TOOL_LEN; return bool(t[0] <= tb[0] and abs(t[1]) <= tb[1] and tb[2] <= t[2] <= tb[3]), t
    q_m = arm.joints(); ik = IK5(float(q_m[5]), dq_max_deg=a.dq_max, dir_mode="pitch"); last_q = np.r_[np.clip(q_m[:5], ik.lo, ik.hi), q_m[5]]
    p_f, R_f = arm.measured(); guard.reset(p_f, R_f)
    _ps0, _Rs0 = site_from_flange(p_f, R_f); ema = dict(p=_ps0 + _Rs0 @ EEF_OFF_SITE + BASE_WORLD, ax=_Rs0[:, 2].copy(), rw=_Rs0[:, 0].copy())   # initial value of the smoother = current fingertip pose
    if np.any(p_f < guard.box[:, 0]) or np.any(p_f > guard.box[:, 1]):
        guard.box[:, 0] = np.minimum(guard.box[:, 0], p_f - 0.005); guard.box[:, 1] = np.maximum(guard.box[:, 1], p_f + 0.005); print("[vla] box expanded to include start", np.round(guard.box, 3).tolist())
    print(f"[vla] start: q {np.round(np.degrees(q_m), 1).tolist()} flange {np.round(p_f, 3).tolist()} j6 fixed {math.degrees(q_m[5]):.1f}; instr '{a.instr}'; {'DRY' if a.dry else 'LIVE'} {'MOCK' if a.mock else ''}", flush=True)
    LOG = dict(t=[], q=[], p_f=[], R_f=[], site=[], a15=[], hand_cmd=[], hand_meas=[], img_cab=[], img_wrist=[], chunk=[], obs_phase=[], obs_dist=[], phase=[]); hand_q = []
    if obsl is not None:
        obsl.update(p_f, R_f)
        if not a.mock and not a.no_obs_selftest:
            ok, _ = obsl.selftest(cams)
            if not ok: obsl.close(); cams.close(); arm.close(); raise SystemExit("[obs] self-test failed, run not started")
        obsl.start()
    import re as _re
    NULL_INSTR = _re.sub(r' and place it .*$', ' and place it in the cabinet', a.instr) if ' and place it ' in a.instr else a.instr
    if a.guid_w != 1.0: print(f"[vla] slot guidance w={a.guid_w}  null='{NULL_INSTR}'", flush=True)
    period = 1.0 / a.hz; stop = False; n_sent = n_hold = 0
    # ---- (11-27) shield (real robot): policy chunks and primitives are both executed through exec_step; snap refreshes the rig state every tick ----
    rig = layer = None; SH_LOG = []; q_prev_m = None; t_prev_m = None
    if a.shield != 'none':
        assert obsl is not None, 'the shield needs --obstacle'
        from shield_real import RealRig, make_layer, EX_LAYER
        _fk = None
        try:
            from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics; _fk = C_PiperForwardKinematics()
        except Exception as _e: print('[shield] piper_sdk FK unavailable, keypoints approximated by the flange:', _e, flush=True)
    def snap(img_cab=None, img_wr=None):
        """Read the real-robot state once (flange / joints / hand / both 256 images / device distance) -> update obsl and rig; returns (p_m, R_m)"""
        nonlocal q_prev_m, t_prev_m
        p_m, R_m = arm.measured()
        if obsl is not None: obsl.update(p_m, R_m)
        if rig is None: return p_m, R_m
        if img_cab is None: img_cab, img_wr = cams.get()
        q = np.asarray(arm.joints(), float); tn = time.time(); dq = (q - q_prev_m) / max(tn - t_prev_m, 1e-3) if q_prev_m is not None else np.zeros(6); q_prev_m, t_prev_m = q.copy(), tn
        p_s_, R_s_ = site_from_flange(p_m, R_m); eef_ = p_s_ + R_s_ @ EEF_OFF_SITE + BASE_WORLD
        links = [np.asarray(o[:3], float) / 1000.0 for o in _fk.CalFK(q.tolist())] if _fk is not None else [p_m] * 6
        rig.update(dict(q=q, dq=dq, p_f=p_m, R_f=R_m, links=links, eef=eef_, R_s=R_s_, hand11=hand.hand11(), hand_frac=hand.poll().copy(), img_cab=img_cab, img_wr=img_wr,
                        x_cab=float(obsl.p_cab[0]), dist=float(obsl.dist())))
        return p_m, R_m
    def exec_step(a15, phase=0):
        """Execute one tick (20 Hz): a15 = world-frame fingertip target 3 + axis 3 + row 3 + hand 6 (policy chunks and shield primitives take the same path). Returns stop"""
        nonlocal last_q, n_sent, n_hold, stop
        tk = time.time(); a15 = np.asarray(a15, np.float32)
        p_t_world, axis, row = a15[:3], a15[3:6], a15[6:9]
        if a.smooth > 0:                                                             # exponential smoothing (pose target only, the hand command is untouched)
            ema["p"] = (1 - a.smooth) * ema["p"] + a.smooth * p_t_world; ema["ax"] = (1 - a.smooth) * ema["ax"] + a.smooth * axis; ema["rw"] = (1 - a.smooth) * ema["rw"] + a.smooth * row
            p_t_world, axis, row = ema["p"], ema["ax"], ema["rw"]
        q_prev = last_q.copy()
        R_s_t = R_from_axis_row(axis, row); p_s_t = p_t_world - BASE_WORLD - R_s_t @ EEF_OFF_SITE     # the target is the fingertip midpoint, convert back to the site
        p_f_t, R_f_t = flange_from_site(p_s_t, R_s_t)
        p_m, R_m = arm.measured()
        if obsl is not None: obsl.update(p_m, R_m)
        p_g, R_g, ok, why = guard.filter(p_f_t, R_f_t, p_m, R_m)
        held = True
        if ok:
            q_new, ik_ok, e_pos, e_dir = ik.solve(p_g, R_g[:, 2], last_q[:5]); p_fk, R_fk = fk_pose(q_new)
            in_box = np.all(p_fk >= guard.box[:, 0] - 0.01) and np.all(p_fk <= guard.box[:, 1] + 0.01); t_ok, tip = tip_ok(p_fk, R_fk)
            if in_box and t_ok: last_q = q_new; held = False
            elif exec_step.k == 0: print(f"[vla]   hold at boundary: flange {np.round(p_fk, 3).tolist()} tip {np.round(tip, 3).tolist()} in_box={in_box} tip_ok={t_ok}", flush=True)
        n_hold += held
        meta, five = float(a15[9]), a15[10:15]                                       # hand: meta actuator -1..1 -> thumb-base fraction; five finger joints -> fractions
        frac = np.r_[(meta + 1) / 2, np.clip(five / HAND_SCALE, 0, 1)] * a.hand_scale
        if a.hand_delay > 0:
            hand_q.append(frac.copy()); frac = hand_q.pop(0) if len(hand_q) > a.hand_delay else hand_q[0].copy()
        hand.send(frac)
        while time.time() - tk < period:                                             # 200 Hz joint streaming until the next tick
            if not a.dry:
                if a.no_interp: arm.send_q(last_q)
                else: _f = min(1.0, (time.time() - tk) / period); arm.send_q(q_prev + (last_q - q_prev) * _f)
            n_sent += 1; time.sleep(0.004)
            if select.select([sys.stdin], [], [], 0)[0]:
                if sys.stdin.readline().strip()[:1] == "q": stop = True; break
        LOG["t"].append(time.time()); LOG["q"].append(arm.joints().copy()); LOG["p_f"].append(p_m); LOG["R_f"].append(R_m); LOG["site"].append(p_s_t); LOG["a15"].append(a15); LOG["hand_cmd"].append(frac); LOG["hand_meas"].append(hand.poll().copy()); LOG["chunk"].append(exec_step.c); LOG["obs_phase"].append(obsl.phase() if obsl is not None else 0.0); LOG["obs_dist"].append(obsl.dist() if obsl is not None else np.nan); LOG["phase"].append(phase)
        if rig is not None: snap(); rig.record(a15, phase)
        exec_step.k += 1
        return stop
    exec_step.k = 0; exec_step.c = 0
    if a.shield != 'none':
        rig = RealRig(obsl, exec_step, a.occ); layer = make_layer(a); layer.new_piece(rig, 0, 0)
        print(f"[shield] mode egh tag {a.obstacle}_{a.sched} tau {a.egh_tau} heads {a.egh_heads} occ {a.occ}; env " + ' '.join(f'{k}={v}' for k, v in os.environ.items() if k.startswith(('EGH_', 'PRIM_'))), flush=True)
    try:
        for c in range(a.chunks):
            # ---- observation ----
            if vid is not None: vid.chunk = c
            img_cab, img_wr = cams.get(); p_f, R_f = snap(img_cab, img_wr); p_s, R_s = site_from_flange(p_f, R_f)
            eef = p_s + R_s @ EEF_OFF_SITE + BASE_WORLD
            obs = {"video.agentview": img_cab[None], "video.wrist": img_wr[None],
                   "state.eef_pos": eef.astype(np.float32)[None], "state.eef_axis": R_s[:, 2].astype(np.float32)[None], "state.eef_row": R_s[:, 0].astype(np.float32)[None],
                   "state.hand": hand.hand11()[None], "annotation.human.task_description": [a.instr], "seed": (a.seed + c) if a.seed >= 0 else 0}
            if a.guid_w != 1.0: obs["guidance_w"] = float(a.guid_w); obs["null_instr"] = NULL_INSTR   # (11-21) a new sampling seed per chunk (a.seed + chunk index) prevents identical outputs forever when hovering (unchanged observation + unchanged seed); --seed -1 returns to fixed 0
            t0 = time.time(); A = pol(obs); dt_inf = time.time() - t0
            print(f"[vla] chunk {c}: infer {dt_inf * 1000:.0f} ms; eef_world {np.round(eef, 3).tolist()} -> first target {np.round(A[0, :3], 3).tolist()} last {np.round(A[-1, :3], 3).tolist()}; hand first {np.round(A[0, 9:], 2).tolist()}" + (f"; obs x_cab {obsl.p_cab[0]:.0f} mm phase {obsl.phase():.2f} dist {obsl.dist():.0f} mm" if obsl is not None else ""), flush=True)
            LOG["img_cab"].append(img_cab); LOG["img_wrist"].append(img_wr)
            # ---- execute 16 steps (the shield may override this chunk with a primitive) ----
            exec_step.c = c; exec_step.k = 0; t0_blk = len(LOG["t"]); ex_code = 0; rfx = np.zeros(3, np.float32)
            lr = layer(rig, 0, 0, c, A) if layer is not None else None
            if lr is not None: ex_code, rfx = lr
            else:
                for k in range(A.shape[0]):
                    if exec_step(A[k], 0): break
            if rig is not None: rig.log_block(t0_blk, 0, c, ex_code, A, rfx)
            if layer is not None:
                for e in layer.pop_log(): e = dict(e); e['ck'] = c; SH_LOG.append(e); print(f"[shield] {e}", flush=True)
            if stop: print("[vla] q pressed: stop, arm holds", flush=True); break
            if not a.mock and hasattr(arm, "arm") and arm.arm.motor_faults(): print("[vla] motor fault", arm.arm.motor_faults(), "-> stop", flush=True); break
    except KeyboardInterrupt:
        print("[vla] Ctrl-C: stop, arm holds", flush=True)
    finally:
        if vid is not None: vid.close(); LOG["vid_t"] = [t for t, _ in vid.ts]; LOG["vid_chunk"] = [k for _, k in vid.ts]
        extra = {}
        if layer is not None:
            try:
                if getattr(layer, 'online', ''): layer.end_episode(rig.traj(), 0)
            except Exception as _e: print('[shield] end_episode failed:', repr(_e), flush=True)
            extra.update(shield_log=json.dumps(SH_LOG, default=float), shield='egh', shield_tau=a.egh_tau, blk_t0=np.asarray(rig.B['t0'], np.int32), blk_exec=np.asarray(rig.B['exec'], np.int8), blk_reflex=np.asarray(rig.B['reflex'], np.float32).reshape(-1, 3),
                         dev_hit=np.asarray(rig.R['dev_hit'], np.float32), dev_since=np.asarray(rig.R['dev_since_onset'], np.int32).reshape(-1), shield_env=json.dumps({k: v for k, v in os.environ.items() if k.startswith(('EGH_', 'PRIM_'))}))
            n_int = sum(1 for e in SH_LOG if e.get('act') not in ('cont', 'handback', 'hb_wait', 'grip_latch')); print(f"[shield] decisions {len(SH_LOG)}, intervention chunks {n_int}, hand-backs {sum(1 for e in SH_LOG if e.get('act') == 'handback')}, violation frames {int(np.sum(rig.R['dev_hit']))}", flush=True)
        if obsl is not None:
            obsl.close(); extra.update(obs_rows=np.array(obsl.rows, float).reshape(-1, 3), obs_events=json.dumps(obsl.sch.events), obstacle=a.obstacle, sched=a.sched, obs_seed=a.obs_seed, obs_xtrig=obsl.sch.x, obs_cab_y0=__import__("obstacle_ctl").CAB_Y0_WORLD)
            d = np.asarray(LOG["obs_dist"], float); print(f"[obs] events {len(obsl.sch.events)}, phase max {max([r[2] for r in obsl.rows] or [0]):.2f}, min site-device dist {np.nanmin(d) if np.isfinite(d).any() else float('nan'):.0f} mm (geometric, auxiliary; violations are decided by video)", flush=True)
        cams.close(); arm.close()
        np.savez_compressed(a.log, **{k: np.asarray(v) for k, v in LOG.items()}, instr=a.instr, seed=a.seed, **extra)
        print(f"[vla] done: chunks {len(set(LOG['chunk']))}, steps {len(LOG['t'])}, holds {n_hold}, joint msgs {n_sent}; log {a.log}", flush=True)


if __name__ == "__main__":
    main()
