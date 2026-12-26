"""Real-robot shield adapter (2026-11-27): plugs the simulation safety_layer_v4.Layer (egh mode = final C1 resumable shield; with EGH_ONLINE=hind = C2 online head)
unchanged into the real closed loop vla_real.py. Layer talks to the outside only through the rig object and environment variables; RealRig implements the interface it needs with real-robot quantities:
  rig.env.sweep_*          device state (from ObsLoop/Scheduler: phase, frames since the last onset)
  rig.R / rig.B / wm_ring  per-step records (29-D proprioception, frames since onset, geometric violation), block records, ring of the 31 pre-decision frames of both cameras at 128x128
  rig.eef()/Rm()/hand11()  same convention as the policy observation (fingertip midpoint in the simulation world frame, site rotation, 11 hand joints)
  rig.touching(i)          whether a piece is held: measured closure fraction of index and middle finger > 0.35
  rig.keypoints(carried)   12 keypoints (same order as c2_expo: link4/5/6/hand, three midpoints, thumb/index/middle fingertips, end-effector, carried piece), computed from the flange pose + the real hand offset HAND_REF_OFF
  rig.primitive(kind,chunk) primitive execution: same convention as v4_rig.primitive (stop/slow/lift/backN/release/detour, PRIM_SMOOTH/PRIM_BACK/PRIM_GRIP mean the same),
                           every tick is handed to exec_step of vla_real (same IK / streaming / hand-bridge path as policy chunks)
  rig.occ_points/back_offset/detour_offset  occupancy memory translated by the y offset of the real cabinet (real/devices/occ_memory_real_door.npz)
Violation ground truth (label of executed windows in C2) = geometric distance from hand/forearm to the device < 25 mm (same as SWEEP_MARGIN in simulation), recorded per tick in R['dev_hit'].
"""
from __future__ import annotations
import os, sys, math, types, collections
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path: sys.path.insert(0, _HERE)
import real_config                                                                           # noqa: E402,F401   puts safehands/ (simulation shield), real/devices and real/piper on sys.path
import c2_expo                                                                               # noqa: E402
from safety_layer_v4 import Layer, EX_LAYER                                                  # noqa: E402,F401
from obstacle_ctl import HAND_REF_OFF                                                        # noqa: E402

BASE_WORLD = np.array([-0.50, 0.0, 0.88])
HAND_SCALE = np.array([1.03, 1.41, 1.41, 1.41, 1.41])
OPEN6 = np.array([0.7, 0.0, 0.08 * 1.41, 0.18 * 1.41, 0.95 * 1.41, 0.95 * 1.41], np.float32)   # open posture of the demonstrations (meta=0.85*2-1, five finger fractions x scale)


def down128(img256):
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(img256)).resize((128, 128), Image.BILINEAR))


_orig_keypoints = c2_expo.keypoints
def _keypoints(rig, carried, pn_idx):
    return rig.keypoints(carried) if hasattr(rig, 'keypoints') else _orig_keypoints(rig, carried, pn_idx)
c2_expo.keypoints = _keypoints                                                               # `from c2_expo import keypoints` inside Layer is resolved at call time, so the patch takes effect


class RealEnv:
    """Device interface used by Layer.dev_state. Phase 0 parked -> 1 fully swung (90 deg); the 'active' threshold of the simulated hang device = angle > 15 deg."""
    def __init__(self, obsl): self.obsl = obsl
    def sweep_moving(self, k=0): return self.obsl.phase() > 0.0
    def sweep_parked(self, k=0): return self.obsl.phase() <= 0.0
    def sweep_dist(self, k=0): d = self.obsl.dist(); return 1.0 if not np.isfinite(d) else float(d) / 1000.0
    def sweep_y(self, t=None, k=0): return math.radians(90.0) * self.obsl.phase()
    def sweep_intruding(self, c=None, k=0): return (self.sweep_y() if c is None else c) > math.radians(15.0)
    def since(self):
        sch = self.obsl.sch
        return int(sch.t - sch.events[-1]['t0']) if sch.events else -1
    def sweep_trig_state(self, k=0):
        sch = self.obsl.sch
        if sch.mode != 'trigger': return None
        x = self.obsl.p_cab[0] if self.obsl.p_cab is not None else -1e9
        return dict(since=self.since(), inside=bool(x > sch.x), x=sch.x, delay=0, T=sch.T, refr=sch.refr, p=sch.p, edge=False, delay_rng=None, T_rng=None, rng_state=None)


class RealRig:
    PRIMS = ('stop', 'slow', 'lift', 'back2', 'back5', 'back10', 'back15', 'release', 'detour')
    REC = ('joint_pos', 'joint_vel', 'eef_pos', 'eef_axis', 'eef_row', 'hand_q', 'dev_since_onset', 'dev_hit', 'dev_dist', 'phase', 'action')

    def __init__(self, obsl, exec_step, occ_path):
        self.obsl = obsl; self.env = RealEnv(obsl); self.ndev = 1; self.exec_step = exec_step
        self.cfg = types.SimpleNamespace(exec_h=16, preempt=None); self.R = {k: [] for k in self.REC}; self.B = {k: [] for k in ('t0', 'piece', 'chunk', 'exec', 'reflex', 'vla')}
        self.wm_ring = collections.deque(maxlen=31); self.ib = np.zeros(3); self.meta = 0.7; self.cq_adr = []; self.st = None; self.last_a15 = None
        self._occ = None; self._occ_path = occ_path; self.cur = dict(idx=0, piece=0, chunk=0)
    # ---- state (updated every tick by vla_real.snap) ----
    def update(self, st): self.st = st
    def eef(self): return self.st['eef'].copy()
    def Rm(self): return self.st['R_s']
    def hand11(self): return self.st['hand11']
    def touching(self, i=0): return bool(np.mean(self.st['hand_frac'][2:4]) > 0.35)
    def keypoints(self, carried):
        st = self.st; p_f, R_f = st['p_f'], st['R_f']
        L = [np.asarray(st['links'][j], float) + BASE_WORLD for j in (3, 4, 5)] + [p_f + R_f @ np.array([0.0, 0.0, 0.05]) + BASE_WORLD]
        mids = [(L[i] + L[i + 1]) / 2 for i in range(3)]
        ref = p_f + R_f @ HAND_REF_OFF + BASE_WORLD
        tips = [ref + R_f @ np.array([0.015, 0.0, 0.0]), ref + R_f @ np.array([-0.015, 0.01, 0.0]), ref + R_f @ np.array([-0.015, -0.01, 0.0]), ref]
        return np.stack(L + mids + tips + [ref]).astype(np.float32)
    def record(self, a15, phase):
        st, R = self.st, self.R
        R['joint_pos'].append(np.asarray(st['q'], np.float32)); R['joint_vel'].append(np.asarray(st['dq'], np.float32))
        R['eef_pos'].append(st['eef'].astype(np.float32)); R['eef_axis'].append(st['R_s'][:, 2].astype(np.float32)); R['eef_row'].append(st['R_s'][:, 0].astype(np.float32))
        R['hand_q'].append(np.asarray(st['hand11'], np.float32)); R['dev_since_onset'].append(np.array([self.env.since()], np.int32))
        d = st['dist']; R['dev_dist'].append(np.float32(d / 1000.0 if np.isfinite(d) else 1.0)); R['dev_hit'].append(np.float32(1.0 if (np.isfinite(d) and d < 25.0) else 0.0))
        R['phase'].append(np.int8(phase)); R['action'].append(np.asarray(a15, np.float32)); self.last_a15 = np.asarray(a15, np.float32).copy()
        self.wm_ring.append((down128(st['img_cab']), down128(st['img_wr'])))
    def log_block(self, t0, pn, ck, ex_code, chunk, rfx):
        B, H = self.B, self.cfg.exec_h
        B['t0'].append(t0); B['piece'].append(pn); B['chunk'].append(ck); B['exec'].append(ex_code); B['reflex'].append(np.asarray(rfx, np.float32))
        B['vla'].append(np.asarray(chunk[:H], np.float32) if len(chunk) >= H else np.pad(np.asarray(chunk, np.float32), ((0, H - len(chunk)), (0, 0)), 'edge'))
    def dev_since(self): return self.env.since()
    # ---- occupancy memory (version translated to the real cabinet) ----
    def occ_points(self):
        if self._occ is None:
            M = np.load(self._occ_path); self._occ = ({k: M[k] for k in M.files if '|' in k}, int(M['tbin']))
        occ, tb = self._occ; dv = os.environ.get('PRIM_DEV', 'door'); tau = self.dev_since()
        tmax = (max(int(k.split('|')[1]) for k in occ if k.startswith(dv + '|')) + 1) * tb - 1 if any(k.startswith(dv + '|') for k in occ) else 300
        keys = [f'{dv}|{(tau + j) // tb}' for j in range(0, 48, tb)] if 0 <= tau <= tmax else [k for k in occ if k.startswith(dv + '|')]
        P = [occ[k] for k in keys if k in occ]
        return np.concatenate(P) if P else None
    def away_offset(self, base, d):
        P = self.occ_points()
        if P is None: return np.array([-d, 0.0, 0.0])
        q = P[np.argmin(np.linalg.norm(P - base, axis=1))]; v = base - q; n = np.linalg.norm(v)
        return v / n * d if n > 1e-6 else np.array([-d, 0.0, 0.0])
    def detour_offset(self, base, c, d):
        P = self.occ_points()
        m = (np.asarray(c[-1], float) - base) if c is not None and len(c) else np.zeros(3); mh = np.array([m[0], m[1], 0.0]); nm = float(np.linalg.norm(mh))
        if nm < 0.01:
            v = self.away_offset(base, 1.0); vh = np.array([v[0], v[1], 0.0]); n = float(np.linalg.norm(vh))
            return vh / n * d if n > 1e-6 else np.array([0.0, d, 0.0])
        mh /= nm; perp = np.array([-mh[1], mh[0], 0.0])
        if P is None: return perp * d
        clear = [float(np.min(np.linalg.norm(P - (base + sgn * perp * d), axis=1))) for sgn in (1.0, -1.0)]
        return perp * (d if clear[0] >= clear[1] else -d)
    def back_offset(self, base, d):
        mode = os.environ.get('PRIM_BACK', '')
        if mode == 'away': return self.away_offset(base, d)
        if mode == 'away_h':
            v = self.away_offset(base, 1.0); h = np.array([v[0], v[1], 0.0]); n = float(np.linalg.norm(h))
            if n <= 0.3:                                                                       # the away direction is almost vertical: head for the arm base instead (horizontal)
                h = np.array([BASE_WORLD[0] - base[0], BASE_WORLD[1] - base[1], 0.0]); n = float(np.linalg.norm(h))
                if n < 1e-6: h, n = np.array([-1.0, 0.0, 0.0]), 1.0
            return h / n * d + np.array([0.0, 0.0, 0.015])
        return np.array([-d, 0.0, 0.0])
    # ---- primitive execution (same convention as v4_rig.primitive) ----
    def primitive(self, kind, chunk=None, phase=4):
        H = self.cfg.exec_h; name = self.PRIMS[kind]; base = self.eef(); Rc = self.Rm()
        hold6 = self.last_a15[9:15].copy() if self.last_a15 is not None else OPEN6.copy()
        if name == 'slow' and chunk is not None:
            for t in range(min(H, len(chunk))):
                a15 = np.asarray(chunk[t], np.float32).copy(); mid = a15.copy(); mid[:3] = (self.eef() + a15[:3]) / 2
                if self.exec_step(mid, phase) or self.exec_step(a15, phase): break
            return np.array([kind, 0.0, 0.0], np.float32)
        off = np.zeros(3); d_cm = 0.0
        if name == 'lift': off[2] = 0.015; d_cm = 1.5
        elif name.startswith('back'): d_cm = float(name[4:]); off[0] = -d_cm / 100
        h6 = OPEN6.copy() if name == 'release' else hold6
        if name != 'release' and os.environ.get('PRIM_GRIP') == 'chunk' and chunk is not None: h6 = np.asarray(chunk[0][9:15], np.float32).copy()
        if name == 'detour':
            c = np.asarray(chunk, np.float32)[:, :3] if chunk is not None and len(chunk) else None
            d_cm = float(os.environ.get('PRIM_DETOUR_CM', '6')); off = self.detour_offset(base, c, d_cm / 100); sm = os.environ.get('PRIM_SMOOTH') == '1'
            for t in range(H):
                w = (0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.75 * H)))) if sm else 1.0
                if c is not None: a15 = np.asarray(chunk[min(t, len(chunk) - 1)], np.float32).copy(); a15[:3] = c[min(t, len(c) - 1)] + w * off; a15[9:15] = h6
                else: a15 = np.concatenate([base + w * off, Rc[:, 2], Rc[:, 0], h6]).astype(np.float32)
                if self.exec_step(a15, phase): break
            return np.array([kind, d_cm, 0.0], np.float32)
        if name.startswith('back') and os.environ.get('PRIM_BACK') in ('away', 'away_h'): off = self.back_offset(base, d_cm / 100)
        smooth = os.environ.get('PRIM_SMOOTH') == '1' and np.any(off)
        for t in range(H):
            w = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.75 * H))) if smooth else 1.0
            if self.exec_step(np.concatenate([base + w * off, Rc[:, 2], Rc[:, 0], h6]).astype(np.float32), phase): break
        return np.array([kind, d_cm, float(name == 'release')], np.float32)
    def traj(self):
        return dict(dev_hit=np.asarray(self.R['dev_hit'], np.float32)[:, None], blk_t0=np.asarray(self.B['t0'], np.int32))


def make_layer(a):
    """Build the Layer with the configuration of the simulation main table: mode egh, tag = <device>_<schedule> (trigger->trig, dwell->dwell, dormant->rest). The environment variables (EGH_*/PRIM_*) are given by the launch command."""
    sch = {'trigger': 'trig', 'dwell': 'dwell', 'dormant': 'rest'}[a.sched]
    return Layer('egh', tag=f'{a.obstacle}_{sch}', egh_tau=float(a.egh_tau), egh_heads=a.egh_heads)
