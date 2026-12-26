"""Real-robot recorder: PiPER arm feedback + Revo2 hand feedback/commands + two D405, sampled together at 20 Hz and stored as npz.

Data sources (all read passively, this script sends no control frame):
- Arm: piper_sdk feedback 0x2A1~0x2A8 / 0x251~ (joint angles, end pose, torque, status); leader commands 0x155~0x157 (if a leader arm is on the bus).
- Hand: 0x1C1 position / 0x1C3 current (feedback); 0x1B1 position command (sniffed on the bus, from revo2_udp_bridge or any other controller).
- Cameras: D405 serial HB_CAM_CAB_SERIAL = in-cabinet (cab), HB_CAM_WRIST_SERIAL = wrist; colour 1280x720@30, resized to --img-w x --img-h before storing.

Keyboard: r starts/ends an episode (numbered automatically), q quits; or the UDP control port (--ctrl-port, default UDP_REC_CTRL = 5030, text): "r" start/end, "q" quit, "mark <text>" logs an event, "meta k=v" sets episode metadata
  (11-14: side button of the mouse in leader_follow.py -> "r"; grasp / open -> "mark grasp.../open"). --no-key does not read the keyboard (background run). One file per episode <out>/ep_XXXX.npz with fields:
  t(N) arm_q(N,6 deg) arm_cmd_q(N,6 deg, nan without a leader) arm_ee(N,6 mm/deg) arm_tau(N,6) arm_ctrl_mode(N) arm_status(N)
  hand_pos(N,6 0~100) hand_cur(N,6) hand_cmd(N,6 0~100, nan without a command)
  img_cab(N,H,W,3 uint8) img_wrist(N,H,W,3) (empty arrays with --cams none) cam_t_cab/cam_t_wrist(N)
  ev_t(M) ev_text(M) events; meta_<k> metadata (from "meta k=v")
Usage:
  python real/piper/record_real.py --out $REAL_DATA/<session> [--cams realsense|none] [--hz 20]
"""
from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import threading
import time
import tty
from typing import Dict, List, Optional

import socket

import can
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import real_config as cfg  # noqa: E402   site configuration (CAN interface, camera serial numbers, UDP ports)
from piper_arm import PiperArm  # noqa: E402
from revo2_can import ID_FB_CUR, ID_FB_POS, ID_POS_CTRL  # noqa: E402

SN_CAB, SN_WRIST = cfg.CAM_CAB_SERIAL, cfg.CAM_WRIST_SERIAL


class HandSniffer:
    """Passive CAN reader: hand feedback + hand command (0x1B1)."""

    def __init__(self, channel: str):
        self.bus = can.Bus(channel=channel, interface="socketcan",
                           can_filters=[{"can_id": i, "can_mask": 0x7FF} for i in (ID_FB_POS, ID_FB_CUR, ID_POS_CTRL)])
        self.pos = np.zeros(6); self.cur = np.zeros(6); self.cmd = np.full(6, np.nan)
        self.t_pos = 0.0; self.t_cmd = 0.0
        self._lock = threading.Lock(); self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True); self._th.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                m = self.bus.recv(0.05)
            except can.CanError:
                break
            if m is None:
                continue
            d = bytes(m.data) + bytes(8)
            with self._lock:
                if m.arbitration_id == ID_FB_POS:
                    self.pos = np.array(list(d[2:8]), float); self.t_pos = m.timestamp
                elif m.arbitration_id == ID_FB_CUR:
                    self.cur = np.array([b - 256 if b > 127 else b for b in d[2:8]], float)
                elif m.arbitration_id == ID_POS_CTRL:
                    self.cmd = np.array(list(d[2:8]), float); self.t_cmd = m.timestamp

    def sample(self):
        with self._lock:
            cmd = self.cmd.copy() if time.time() - self.t_cmd < 0.5 else np.full(6, np.nan)
            return self.pos.copy(), self.cur.copy(), cmd, self.t_pos

    def close(self):
        self._stop.set(); self._th.join(0.5); self.bus.shutdown()


class D405:
    def __init__(self, sn: str, w: int, h: int, exposure: Optional[int]):
        import pyrealsense2 as rs
        self.rs = rs; self.sn = sn; self.w, self.h = w, h
        self.pipe = rs.pipeline(); prof = None; last_err = None
        # USB3: 1280x720@30; on USB2 (480M) fall back in this order
        for (cw, ch, fps) in ((1280, 720, 30), (848, 480, 30), (640, 480, 30), (640, 480, 15), (424, 240, 30)):
            c = rs.config(); c.enable_device(sn); c.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, fps)
            try:
                prof = self.pipe.start(c); self.mode = (cw, ch, fps); break
            except RuntimeError as e:
                last_err = e; continue
        if prof is None:
            raise RuntimeError(f"no color profile works: {last_err}")
        usb = prof.get_device().get_info(rs.camera_info.usb_type_descriptor)
        print(f"[rec] cam {sn} color {self.mode[0]}x{self.mode[1]}@{self.mode[2]} usb{usb}", flush=True)
        if exposure is not None:
            for s in prof.get_device().query_sensors():
                for opt, val in ((rs.option.enable_auto_exposure, 0), (rs.option.exposure, exposure)):
                    if s.supports(opt):
                        try: s.set_option(opt, val)
                        except Exception: pass
        self.img = np.zeros((h, w, 3), np.uint8); self.t = 0.0; self.n = 0
        self._lock = threading.Lock(); self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import cv2
        while not self._stop.is_set():
            try:
                f = self.pipe.wait_for_frames(1000)
            except Exception:
                continue
            cf = f.get_color_frame()
            if not cf:
                continue
            img = np.asanyarray(cf.get_data())
            if self.h <= 0:
                self.h = int(round(self.w * img.shape[0] / img.shape[1]))
                with self._lock:
                    self.img = np.zeros((self.h, self.w, 3), np.uint8)
            if (img.shape[1], img.shape[0]) != (self.w, self.h):
                img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
            with self._lock:
                self.img = img[:, :, ::-1].copy(); self.t = time.time(); self.n += 1   # stored as RGB

    def sample(self):
        with self._lock:
            return self.img.copy(), self.t

    def close(self):
        self._stop.set()
        try: self.pipe.stop()
        except Exception: pass


class KeyPoller:
    def __init__(self):
        self.fd = sys.stdin.fileno(); self.old = termios.tcgetattr(self.fd); tty.setcbreak(self.fd)

    def get(self) -> Optional[str]:
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1) if r else None

    def restore(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--can", default=cfg.CAN_FOLLOWER)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--cams", default="realsense", choices=["realsense", "none"])
    ap.add_argument("--img-w", type=int, default=640); ap.add_argument("--img-h", type=int, default=0, help="<=0: keep the source aspect ratio")
    ap.add_argument("--exposure", type=int, default=None, help="manual exposure (us); default auto")
    ap.add_argument("--auto-sec", type=float, default=0.0, help=">0: do not wait for a key, record this many seconds automatically and quit (self-test)")
    ap.add_argument("--ctrl-port", type=int, default=cfg.UDP_REC_CTRL, help="UDP control port; 0 = off")
    ap.add_argument("--no-key", action="store_true", help="do not read the keyboard (stdin not a terminal / background run)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    arm = PiperArm(a.can)
    if not arm.connect():
        print("[rec] no arm feedback: run piper_arm.py --follower first", flush=True); return
    hand = HandSniffer(a.can)
    cams: Dict[str, D405] = {}
    if a.cams == "realsense":
        for name, sn in (("cab", SN_CAB), ("wrist", SN_WRIST)):
            try:
                cams[name] = D405(sn, a.img_w, a.img_h, a.exposure); print(f"[rec] cam {name} {sn} up", flush=True)
            except Exception as e:
                print(f"[rec] cam {name} {sn} FAIL: {e}", flush=True)
    t0 = time.time()
    while cams and any(c.n == 0 for c in cams.values()) and time.time() - t0 < 5.0:
        time.sleep(0.05)
    for name, c in cams.items():
        print(f"[rec] cam {name} first frame {'OK' if c.n else 'MISSING'} shape={c.img.shape}", flush=True)
        a.img_h = max(a.img_h, c.img.shape[0])
    time.sleep(0.2)

    existing = sorted(f for f in os.listdir(a.out) if f.startswith("ep_") and f.endswith(".npz"))
    ep = int(existing[-1][3:7]) + 1 if existing else 0
    buf: Optional[Dict[str, List]] = None
    kp = None if (a.auto_sec > 0 or a.no_key) else KeyPoller()
    ctl = None
    if a.ctrl_port:
        ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); ctl.bind(("127.0.0.1", a.ctrl_port)); ctl.setblocking(False)
    meta: Dict[str, str] = {}
    period = 1.0 / a.hz; t_next = time.time(); t_auto0 = time.time(); started_auto = False
    print(f"[rec] ready. next episode ep_{ep:04d}. r=start/end q=quit (cams={list(cams)})", flush=True)

    def flush(buf):
        nonlocal ep
        if not buf or len(buf["t"]) < 5:
            print("[rec] episode too short, not saved", flush=True); return
        ev = buf.pop("_events", []); out = {k: np.asarray(v) for k, v in buf.items()}
        out["ev_t"] = np.asarray([e[0] for e in ev], float); out["ev_text"] = np.asarray([e[1] for e in ev], dtype=str)
        for mk, mv in meta.items(): out[f"meta_{mk}"] = np.asarray(mv)
        for cname in ("cab", "wrist"):
            if f"img_{cname}" not in out:
                out[f"img_{cname}"] = np.zeros((0, a.img_h, a.img_w, 3), np.uint8); out[f"cam_t_{cname}"] = np.zeros(0)
        path = os.path.join(a.out, f"ep_{ep:04d}.npz"); np.savez(path, **out)
        n = len(out["t"]); dt = np.diff(out["t"])
        print(f"[rec] saved {path} N={n} {n/(out['t'][-1]-out['t'][0]+1e-9):.1f} Hz jitter_max={dt.max()*1e3:.0f} ms "
              f"hand_cmd_valid={np.isfinite(out['hand_cmd'][:,0]).mean():.0%}", flush=True); ep += 1

    try:
        while True:
            k = kp.get() if kp else None
            if ctl is not None:
                while True:
                    try: msg = ctl.recv(256).decode(errors="ignore").strip()
                    except BlockingIOError: break
                    if msg in ("r", "q"): k = msg
                    elif msg.startswith("mark "):
                        if buf is not None: buf["_events"].append((time.time(), msg[5:])); print(f"[rec]   mark: {msg[5:]}", flush=True)
                    elif msg == "snap":                                                   # grab the current frames of both cameras and save a png (to check the live view / lighting; no episode is recorded)
                        try:
                            from PIL import Image, ImageDraw
                            tiles = []
                            for cname in ("cab", "wrist"):
                                if cname in cams:
                                    img, _ = cams[cname].sample(); Y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
                                    tiles.append((cname, img, float(Y.mean()), float(100 * (Y < 30).mean())))
                            W = sum(t[1].shape[1] + 10 for t in tiles); H = max(t[1].shape[0] for t in tiles) + 20
                            canvas = Image.new("RGB", (W, H), (30, 30, 30)); d = ImageDraw.Draw(canvas); x = 5
                            for cname, img, mean, dark in tiles:
                                canvas.paste(Image.fromarray(img), (x, 20)); d.text((x, 4), f"{cname}  mean {mean:.0f}  dark {dark:.0f}%  {time.strftime('%H:%M:%S')}", fill=(255, 255, 0)); x += img.shape[1] + 10
                            sp = os.path.join(a.out, "snap_latest.png"); canvas.save(sp); print(f"[rec]   snap -> {sp} " + " ".join(f"{t[0]}:{t[2]:.0f}/{t[3]:.0f}%" for t in tiles), flush=True)
                        except Exception as e:
                            print(f"[rec]   snap failed: {e}", flush=True)
                    elif msg.startswith("meta ") and "=" in msg:
                        mk, mv = msg[5:].split("=", 1); meta[mk.strip()] = mv.strip(); print(f"[rec]   meta {mk.strip()}={mv.strip()}", flush=True)
            if a.auto_sec > 0 and not started_auto:
                k = "r"; started_auto = True
            if a.auto_sec > 0 and buf is not None and time.time() - t_auto0 > a.auto_sec:
                k = "q"
            if k == "q":
                if buf is not None: flush(buf)
                break
            if k == "r":
                if buf is None:
                    buf = {kk: [] for kk in ("t", "arm_q", "arm_cmd_q", "arm_ee", "arm_tau", "arm_ctrl_mode", "arm_status",
                                            "hand_pos", "hand_cur", "hand_cmd", "hand_t")}
                    for cname in cams: buf[f"img_{cname}"] = []; buf[f"cam_t_{cname}"] = []
                    buf["_events"] = []
                    t_next = time.time(); t_auto0 = time.time(); print(f"[rec] * ep_{ep:04d} started meta={meta}", flush=True)
                else:
                    flush(buf); buf = None
            now = time.time()
            if now < t_next:
                time.sleep(min(0.002, t_next - now)); continue
            t_next += period
            if buf is None:
                continue
            st = arm.status()
            buf["t"].append(now); buf["arm_q"].append(arm.joint_deg())
            buf["arm_cmd_q"].append(arm.leader_cmd_deg() if arm.leader_cmd_hz() > 0 else [np.nan] * 6)
            buf["arm_ee"].append(arm.end_pose()); buf["arm_tau"].append(arm.effort())
            buf["arm_ctrl_mode"].append(int(st.ctrl_mode)); buf["arm_status"].append(int(st.arm_status))
            hp, hc, hcmd, ht = hand.sample()
            buf["hand_pos"].append(hp); buf["hand_cur"].append(hc); buf["hand_cmd"].append(hcmd); buf["hand_t"].append(ht)
            for cname, cam in cams.items():
                img, ct = cam.sample(); buf[f"img_{cname}"].append(img); buf[f"cam_t_{cname}"].append(ct)
    finally:
        if kp: kp.restore()
        for cam in cams.values(): cam.close()
        hand.close(); arm.close()


if __name__ == "__main__":
    main()
