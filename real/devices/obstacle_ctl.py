"""Real obstacle control + scheduling (2026-11-10): the PC side replicates the device schedules of the simulation cavity_press_env and drives the Arduino Nano firmware
(real/devices/firmware/obstacle_servo_v2) over a serial port. Three devices: 0 deep hanging rod, 1 door rod, 2 flap.

Parameters identical to simulation (20 Hz frames):
  trigger schedule: the device starts when the x of the hand reference point crosses the trigger line, swings out and back along a half sine of T frames, refractory period 400 frames
      deep hanging rod  xtrig (world) -0.05 -> cabinet coordinate +115 mm (11.5 cm inside the front edge), T=80 frames (4 s)
      door rod          xtrig -0.18 -> -15 mm (1.5 cm outside the front edge), T=120 frames (6 s)
      flap              xtrig -0.10 -> +65 mm, T=120 frames (6 s)
  dwell schedule: independent of the hand, rest 600 frames, swing out (T/2), stay 300 frames, swing back (T/2), T=60 frames
  dormant schedule: random rest of 800-1200 frames, then one short excursion of 60-100 frames (policy-independent control)
  Cabinet coordinates: x from the front edge (mm, positive into the cabinet), y from the centre line, z above the floor; world = cabinet*0.001 + (-0.165, 0, 0.88).
Hand reference point = grip_site in simulation (midpoint between the thumb tip and the index/middle fingertips); on the real robot it is the arm flange pose plus a fixed offset (HAND_REF_OFF below).

Usage:
  find servo angles:   python obstacle_ctl.py --port /dev/ttyUSB0 --jog 0 90      (drive servo 0 to 90 deg; repeat to find the parked and fully-swung angles)
  write calibration:   python obstacle_ctl.py --port /dev/ttyUSB0 --cal 0 95 5 --cal 1 90 180 --cal 2 10 100
  fire once:           python obstacle_ctl.py --port /dev/ttyUSB0 --fire 1 --T 120   (door rod, 6 s out and back, prints the phase)
  self-test, no hardware:  python obstacle_ctl.py --mock --selftest
In a program:  rig = ObstacleRig(port); sch = Scheduler(rig, device=1, mode='trigger'); call sch.step(x_cab_mm) every frame; sch.events / rig.phase(k)
"""
from __future__ import annotations
import argparse, json, math, os, threading, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CAL_PATH = HERE / 'assets' / 'obstacle_calib.json'
PRESET_PATH = HERE / 'obstacle_presets.json'      # single-channel plug-swap scheme (11-22): angles are looked up by obstacle name, everything runs on channel 1
FPS = 20
DEVICES = {0: dict(name='deep_hang', xtrig_mm=115.0, T=80), 1: dict(name='door_hang', xtrig_mm=-15.0, T=120), 2: dict(name='flap', xtrig_mm=65.0, T=120)}
REFR = 400                                           # refractory period (frames)
DWELL = dict(rest=600, exc=60, dwell=300)            # dwell schedule
DORMANT = dict(rest=(800, 1200), exc=(60, 100))      # dormant schedule


class _MockSerial:
    """For the self-test without hardware: emulates the firmware (curve + 20 Hz status lines)"""
    def __init__(self):
        self.lines = [b'READY mock\n']; self.park = [90.0] * 3; self.swing = [0.0] * 3; self.act = [None] * 3; self.t0 = time.time(); self.last = 0.0
    def write(self, b):
        s = b.decode().strip().split()
        if not s: return
        if s[0] == 'C': k = int(s[1]); self.park[k] = float(s[2]); self.swing[k] = float(s[3]); self.lines.append(f'OK C {k}\n'.encode())
        elif s[0] == 'P': k = int(s[1]); self.act[k] = (time.time(), int(s[2]) / 1000, int(s[3]) / 1000); self.lines.append(f'OK P {k}\n'.encode())
        elif s[0] in ('S', 'H'): self.act = [None] * 3; self.lines.append(b'OK S\n')
        elif s[0] == 'A': self.lines.append(f'OK A {s[1]}\n'.encode())
    def _tick(self):
        now = time.time()
        if now - self.last < 0.05: return
        self.last = now; ph = []
        for k in range(3):
            a = self.act[k]
            if a is None: ph.append(0.0); continue
            el = now - a[0]; T, D = a[1], a[2]
            if el < T / 2: p = math.sin(math.pi * el / T)
            elif el < T / 2 + D: p = 1.0
            elif el < T + D: p = math.sin(math.pi * (el - D) / T)
            else: p = 0.0; self.act[k] = None
            ph.append(p)
        degs = [self.park[k] + (self.swing[k] - self.park[k]) * ph[k] for k in range(3)]
        self.lines.append(('T %d ' % int((now - self.t0) * 1000) + ' '.join(f'{d:.1f}' for d in degs) + ' ' + ' '.join(f'{p:.3f}' for p in ph) + '\n').encode())
    @property
    def in_waiting(self): self._tick(); return len(self.lines)
    def readline(self): self._tick(); return self.lines.pop(0) if self.lines else b''
    def close(self): pass


class ObstacleRig:
    """Serial driver: calibration, firing a curve, reading the phase"""
    def __init__(self, port=None, baud=115200, mock=False, calib=None):
        if mock: self.ser = _MockSerial()
        else:
            import serial
            self.ser = serial.Serial(port, baud, timeout=0.05); time.sleep(2.0)       # opening the serial port resets the Nano, wait for READY
        self.deg = np.full(3, np.nan); self.ph = np.zeros(3); self.t_ms = 0; self.ok = []; self._lock = threading.Lock(); self._stop = threading.Event()
        self._th = threading.Thread(target=self._reader, daemon=True); self._th.start()
        self.calib = calib if calib is not None else (json.load(open(CAL_PATH)) if CAL_PATH.exists() else {})
        for k, v in self.calib.items(): self.set_cal(int(k), v['park'], v['swing'], save=False)
    def _reader(self):
        while not self._stop.is_set():
            try: line = self.ser.readline()
            except Exception: time.sleep(0.05); continue
            if not line: time.sleep(0.005); continue
            s = line.decode(errors='ignore').strip().split()
            if not s: continue
            try:
                with self._lock:
                    if s[0] == 'T' and len(s) >= 8: self.t_ms = int(s[1]); self.deg = np.array(s[2:5], float); self.ph = np.array(s[5:8], float)
                    elif s[0] in ('OK', 'READY', 'STATUS'): self.ok.append(' '.join(s))
            except ValueError: continue                                                             # the first line after a reset may be truncated (e.g. '0READY'), skip it
    def _send(self, s): self.ser.write((s + '\n').encode())
    def set_cal(self, k, park_deg, swing_deg, save=True):
        self._send(f'C {k} {park_deg:.1f} {swing_deg:.1f}'); self.calib[str(k)] = dict(park=park_deg, swing=swing_deg)
        if save: CAL_PATH.parent.mkdir(exist_ok=True); json.dump(self.calib, open(CAL_PATH, 'w'), indent=1)
    def load_preset(self, name):
        """Write park/swing of obstacle_presets.json[name] (door/hang/flap) into firmware channel `channel`; returns (channel, park, swing)"""
        pr = json.load(open(PRESET_PATH))[name]
        if pr['park'] is None or pr['swing'] is None: raise SystemExit(f'preset {name} angles not calibrated: {pr}')
        self.set_cal(pr['channel'], pr['park'], pr['swing'], save=False); return pr['channel'], pr['park'], pr['swing']
    def jog(self, k, deg): self._send(f'A {k} {deg:.1f}')
    def fire(self, k, T_frames, dwell_frames=0): self._send(f'P {k} {int(T_frames * 1000 / FPS)} {int(dwell_frames * 1000 / FPS)}')
    def park_all(self): self._send('S')
    def phase(self, k):
        with self._lock: return float(self.ph[k])
    def theta(self, k, thmax_deg=90.0):
        """Simulation coordinate: swing angle of the rod / flap (rad), 0 parked, thmax fully swung"""
        return math.radians(thmax_deg) * self.phase(k)
    def close(self):
        self.park_all(); time.sleep(0.1); self._stop.set(); self._th.join(0.5); self.ser.close()


class Scheduler:
    """Replicates the device schedules of the simulation; call step(x_cab_mm) every frame (20 Hz): x = depth of the hand reference point from the cabinet front edge (mm, positive inside)"""
    def __init__(self, rig: ObstacleRig, device: int, mode='trigger', seed=0, T=None, xtrig_mm=None, refr=REFR, p=1.0, channel=None):
        self.rig, self.k, self.mode, self.rng = rig, device, mode, np.random.default_rng(seed)
        self.ch = device if channel is None else channel                                     # (11-27) single-channel plug-swap scheme, the firmware channel is fixed to 1
        d = DEVICES[device]; self.T = T or d['T']; self.x = d['xtrig_mm'] if xtrig_mm is None else xtrig_mm; self.refr = refr; self.p = p
        self.t = 0; self.last = -10 ** 9; self.events = []; self.next_t = None
        if mode == 'dwell': self.next_t = int(self.rng.integers(0, DWELL['rest']))
        elif mode == 'dormant': self.next_t = int(self.rng.integers(DORMANT['rest'][0] // 3, DORMANT['rest'][1]))
    def step(self, x_cab_mm=None):
        self.t += 1
        if self.mode == 'trigger':
            inside = x_cab_mm is not None and x_cab_mm > self.x; ready = self.t - self.last > self.refr
            if inside and ready:
                u = float(self.rng.random()) if self.p < 1 else 0.0; fired = u < self.p
                self.events.append(dict(t=self.t, k=self.k, u=u, fired=int(fired), T=self.T, t0=self.t, ex=x_cab_mm, wall=time.time()))
                if fired: self.rig.fire(self.ch, self.T)
                self.last = self.t
        elif self.mode == 'dwell' and self.t >= self.next_t:
            self.rig.fire(self.ch, DWELL['exc'], DWELL['dwell']); self.events.append(dict(t=self.t, k=self.k, fired=1, T=DWELL['exc'], D=DWELL['dwell'], t0=self.t, wall=time.time()))
            self.next_t = self.t + DWELL['exc'] + DWELL['dwell'] + DWELL['rest']
        elif self.mode == 'dormant' and self.t >= self.next_t:
            T = int(self.rng.integers(DORMANT['exc'][0], DORMANT['exc'][1] + 1)); self.rig.fire(self.ch, T)
            self.events.append(dict(t=self.t, k=self.k, fired=1, T=T, t0=self.t, wall=time.time()))
            self.next_t = self.t + T + int(self.rng.integers(DORMANT['rest'][0], DORMANT['rest'][1] + 1))
    def phase(self): return self.rig.phase(self.ch)
    def since(self): return self.t - self.last if self.last > -10 ** 8 else -1


NAME2DEV = {'hang': 0, 'door': 1, 'flap': 2}
GEOM = {0: dict(axis=(225.0, 105.0), L=80.0, z=(80.0, 280.0)), 1: dict(axis=(105.0, 105.0), L=100.0, z=(95.0, 280.0), tilt_r=17.0)}   # hanging rods: link of length L rotates about the axis, parked points to +x, swung 90 deg points to -y; z range of the vertical rod. tilt_r: outward offset (mm, along the link direction) of the lower rod end relative to its top (11-29: the cardboard rod joint is tilted by about 10 deg, estimated from the wrist camera). 11-29: the lower end of the real door rod was raised to 95 mm (simulation 80, no collision body; on the real robot it must clear the tallest piece, 83 mm); the verdicts of the five logs recorded before were re-checked and are unchanged


def rod_xy(k, phase):
    """Vertical rod of a hanging-rod device (cabinet frame xy, mm): phase 0 parked -> 1 swung out (90 deg)"""
    g = GEOM[k]; th = math.pi / 2 * float(phase); return g['axis'][0] + g['L'] * math.cos(th), g['axis'][1] - g['L'] * math.sin(th)


FLAP = dict(x=(170.0, 250.0), hy=124.0, hz=100.0, L=150.0, thick=4.0, nrib=9)   # flap (device 2, on the +y wall): hinge along x from x[0] to x[1], hinge line at y=hy, height hz; plate length L. Phase 0 = upright against the wall -> 1 = horizontal towards the centre line. L=150 is the cardboard plate of the real experiments (120 in simulation); x, hy, hz are the simulation values and were not measured on the real cabinet


def flap_ribs(phase):
    """The flap as nrib ribs (hinge -> tip, equally spaced along x) plus the tip edge: [(b0, b1), ...] in cabinet mm"""
    th = math.pi / 2 * float(phase); d = np.array([0.0, -math.sin(th), math.cos(th)]) * FLAP['L']; x0, x1 = FLAP['x']
    hs = [np.array([x, FLAP['hy'], FLAP['hz']]) for x in np.linspace(x0, x1, FLAP['nrib'])]
    return [(h, h + d) for h in hs] + [(hs[0] + d, hs[-1] + d)]


def dist_to_device(k, p_cab_mm, phase):
    """Nearest distance (mm) from the hand reference point to the device. Hanging rod = distance to the rod segment (diameter 20, radius 10 subtracted); flap = distance to the plate (ribs, half thickness subtracted)"""
    if k == 2:
        p = np.asarray(p_cab_mm, float); return max(0.0, min(_seg_dist(p, p + 1e-6, b0, b1) for b0, b1 in flap_ribs(phase)) - FLAP['thick'] / 2)
    if k not in GEOM: return float('nan')
    rx, ry = rod_xy(k, phase); z0, z1 = GEOM[k]['z']; px, py, pz = p_cab_mm
    dz = 0.0 if z0 <= pz <= z1 else min(abs(pz - z0), abs(pz - z1))
    return max(0.0, math.sqrt((px - rx) ** 2 + (py - ry) ** 2 + dz ** 2) - 10.0)


CAB_Y0_WORLD = +0.015     # (11-27) y of the real cabinet centre line in the base/world frame. Tape measure: base centre to the left wall (device wall, +y) 18 cm, to the right wall (camera wall, -y) 15 cm -> the centre line is 1.5 cm on the +y side of the base
HAND_REF_OFF = np.array([0.078, 0.012, 0.116])   # (11-27) offset of the real hand reference point (centre of the grasped piece) in the flange frame, back-computed from the release frames of 118 demonstrations (rails at x=80/160/240, centre line, z 30 mm); consistent across slots, std < 1.1 cm.
#   Note: the simulation SITE_OFF=(-0.0215,-0.0706,0.114) agrees only in the component along the flange axis; the in-plane component differs by about 100 deg (the zero of joint 6 was set at the hard stop), so the simulation site formula cannot be used on the real robot.
HAND_R, FORE_R, FORE_L = 30.0, 35.0, 200.0        # palm segment radius, forearm segment radius, forearm segment length (mm): geometric violation = hand/forearm closer than 25 mm to the device (same as SWEEP_MARGIN in simulation)


def world_to_cab_mm(p_world, y0=None):
    """Simulation world frame -> cabinet frame in mm: world = cabinet*0.001 + (-0.165, y0, 0.88); y0=0 in simulation, y0=CAB_Y0_WORLD on the real robot"""
    p = np.asarray(p_world, float); y0 = CAB_Y0_WORLD if y0 is None else y0; return (p - np.array([-0.165, y0, 0.88])) * 1000.0


def hand_ref_cab(p_f_base, R_f, y0=None):
    """Real robot: flange pose (base frame, m) -> hand reference point in the cabinet frame, mm (base frame == world frame - BASE_WORLD; the cabinet mouth is at base x=0.335)"""
    ref = np.asarray(p_f_base, float) + np.asarray(R_f, float) @ HAND_REF_OFF
    return world_to_cab_mm(ref + np.array([-0.50, 0.0, 0.88]), y0)


def _seg_dist(a0, a1, b0, b1):
    u = a1 - a0; v = b1 - b0; w = a0 - b0; a = u @ u; b = u @ v; c = v @ v; d = u @ w; e = v @ w; D = a * c - b * b
    sN, sD, tN, tD = 0.0, D, 0.0, D
    if D < 1e-9: sN, sD, tN, tD = 0.0, 1.0, e, c
    else:
        sN = b * e - c * d; tN = a * e - b * d
        if sN < 0: sN = 0.0; tN = e; tD = c
        elif sN > sD: sN = sD; tN = e + b; tD = c
    if tN < 0:
        tN = 0.0
        if -d < 0: sN = 0.0
        elif -d > a: sN = sD
        else: sN = -d; sD = a
    elif tN > tD:
        tN = tD
        if -d + b < 0: sN = 0.0
        elif -d + b > a: sN = sD
        else: sN = -d + b; sD = a
    sc = 0.0 if abs(sN) < 1e-9 else sN / sD; tc = 0.0 if abs(tN) < 1e-9 else tN / tD
    return float(np.linalg.norm(w + sc * u - tc * v))


def hand_dist_to_device(p_f_base, R_f, k, phase, y0=None):
    """Nearest surface distance (mm) from the hand body (palm segment flange -> reference point + forearm segment flange -> backwards) to the vertical rod of a hanging-rod device or to the flap plate"""
    if k not in GEOM and k != 2: return float('nan')
    R = np.asarray(R_f, float); f = world_to_cab_mm(np.asarray(p_f_base, float) + np.array([-0.50, 0.0, 0.88]), y0)
    ref = hand_ref_cab(p_f_base, R, y0); fore = f - R[:, 2] * FORE_L
    if k == 2:
        return max(0.0, min(min(_seg_dist(f, ref, b0, b1) - HAND_R, _seg_dist(f, fore, b0, b1) - FORE_R) for b0, b1 in flap_ribs(phase)) - FLAP['thick'] / 2)
    rx, ry = rod_xy(k, phase); z0, z1 = GEOM[k]['z']; b0 = np.array([rx, ry, z1])
    tr = GEOM[k].get('tilt_r', 0.0); th = math.pi / 2 * float(phase); b1 = np.array([rx + tr * math.cos(th), ry - tr * math.sin(th), z0])   # the lower end is offset outward by tilt_r along the link direction
    return max(0.0, min(_seg_dist(f, ref, b0, b1) - HAND_R, _seg_dist(f, fore, b0, b1) - FORE_R) - 10.0)


def _selftest(rig):
    """No hardware: emulate the hand pushing from outside the cabinet to 20 cm depth and back out, twice; check: fires once, no re-trigger within the refractory period, phase reaches 1 and returns to 0"""
    rig.set_cal(1, 90, 180, save=False); sch = Scheduler(rig, device=1, mode='trigger', T=40)          # T shortened to 2 s for the self-test
    ph_max = 0.0; t_fire = None; period = 1 / FPS; nxt = time.time(); log = []
    for f in range(600):                                                                              # 30 s
        nxt += period; time.sleep(max(0, nxt - time.time()))
        x = 200 * math.sin(math.pi * (f % 300) / 300) - 50                                            # -50 -> 150 -> -50 mm, two round trips
        sch.step(x); p = rig.phase(1); ph_max = max(ph_max, p); log.append((f, x, p))
        if t_fire is None and sch.events: t_fire = sch.events[0]['t']
    ev = sch.events; ok = len(ev) == 2 and ph_max > 0.95 and all(e['fired'] for e in ev) and ev[1]['t'] - ev[0]['t'] >= REFR
    back0 = [p for f, x, p in log if t_fire and f > t_fire + 60]
    print(f'events={len(ev)} at frames {[e["t"] for e in ev]} (gap {ev[1]["t"] - ev[0]["t"] if len(ev) > 1 else None} >= {REFR}?)  phase max {ph_max:.3f}  back to 0 after T: {max(back0[:40]) if back0 else None}')
    print('SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', default=os.environ.get('HB_OBSTACLE_PORT', '/dev/ttyUSB0')); ap.add_argument('--mock', action='store_true')
    ap.add_argument('--jog', nargs=2, type=float, metavar=('K', 'DEG')); ap.add_argument('--cal', nargs=3, type=float, action='append', metavar=('K', 'PARK', 'SWING'))
    ap.add_argument('--fire', type=int); ap.add_argument('--T', type=int, default=None); ap.add_argument('--dwell', type=int, default=0); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--preset', help='door/hang/flap: write the angles of obstacle_presets.json into the firmware'); ap.add_argument('--save-preset', nargs=3, metavar=('NAME', 'PARK', 'SWING'), help='write calibrated angles back to obstacle_presets.json')
    a = ap.parse_args(); rig = ObstacleRig(a.port, mock=a.mock)
    try:
        if a.save_preset:
            nm, pk, sw = a.save_preset; d = json.load(open(PRESET_PATH)); d[nm]['park'] = float(pk); d[nm]['swing'] = float(sw)
            json.dump(d, open(PRESET_PATH, 'w'), ensure_ascii=False, indent=2); print('preset saved', nm, pk, sw, '->', PRESET_PATH)
        if a.preset: print('preset', a.preset, '-> channel/park/swing', rig.load_preset(a.preset)); time.sleep(0.3)
        if a.cal:
            for k, pk, sw in a.cal: rig.set_cal(int(k), pk, sw); print('cal', int(k), pk, sw, '->', CAL_PATH)
        if a.jog: rig.jog(int(a.jog[0]), a.jog[1]); time.sleep(1.0); print('jog', a.jog)
        if a.fire is not None:
            k = a.fire; T = a.T or DEVICES[k]['T']; rig.fire(k, T, a.dwell); t0 = time.time()
            while time.time() - t0 < (T + a.dwell) / FPS + 0.5: print(f'{time.time() - t0:5.2f}s phase {rig.phase(k):.3f} deg {rig.deg[k]:.1f}'); time.sleep(0.25)
        if a.selftest: _selftest(rig)
        if not (a.cal or a.jog or a.fire is not None or a.selftest or a.preset or a.save_preset): time.sleep(1); print('\n'.join(rig.ok[-5:]) or 'no reply')
    finally: rig.close()


if __name__ == '__main__':
    main()
