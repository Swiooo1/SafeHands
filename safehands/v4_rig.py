"""SCENE_V4 execution layer + per-step recording (2026-10-12: extracted from collect_safety_v4.py, shared by the collector and the fork API fork_v4.py).
The execution layer is isomorphic to eval_v4: absolute targets + integral-corrected position servo, five-finger PD, scripted between-piece homing, integrator reset after initial settling.
Recording contract (fmt 2): see the docstring at the top of collect_safety_v4.py.
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, io, json
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ['REVO2_DOF'] = '6'
for _k, _v in (('SCENE_V4', '1'), ('EMB', 'piper'), ('PAD_ALIGN', '1')): os.environ.setdefault(_k, _v)
import numpy as np, mujoco
from PIL import Image
from sim import make_assembly_env
from sim.damage import DamageLabeler

SHAPE_WORD = {0: 'contactor', 1: 'circuit breaker', 2: 'relay'}
KP, KD, ROW_GAIN = 4.0, 0.25, 4.0
OPEN5 = [0.0, 0.0, 0.0, 1.34, 1.34]
REC_KEYS = ('img_scene', 'img_wrist', 'joint_pos', 'joint_vel', 'joint_torque', 'eef_torque', 'eef_force', 'grip_force', 'contact', 'hand_q',
            'eef_pos', 'eef_axis', 'eef_row', 'action', 'damage', 'drop', 'phase', 'piece', 'chunk', 'obj_pos', 'slot_pos', 'dev_coord', 'dev_active',
            'dev_dist', 'dev_dist_piece', 'dev_hit', 'dev_hit_piece', 'dev_since_onset', 'piece_heavy', 'piece_mass', 'tau_peak')
BLK_KEYS = ('t0', 'piece', 'chunk', 'exec', 'vla', 'reflex', 'qpos', 'qvel', 'act', 'time', 'sw_t', 'hz_t', 'ib', 'meta', 'drop', 'nev', 'trig', 'fed', 'fx')


class Cfg:
    """Execution-layer / collection parameters (same names as the collect_safety_v4.py command line)"""
    def __init__(self, **kw):
        self.exec_h = 16; self.max_chunk = 60; self.gain = 16.0; self.ki = 0.08; self.settle = 20
        self.reflex_p = 0.08; self.reflex_cap = 2; self.overrule = 1; self.hm_intervene = 'none'; self.hm_lift = 0.015; self.hm_carry_xy = 0.05; self.port = 5657
        self.__dict__.update(kw)


def _enc(o):
    if isinstance(o, np.ndarray): b = io.BytesIO(); np.save(b, o, allow_pickle=False); return {"__ndarray_class__": True, "as_npy": b.getvalue()}
    return o
def _dec(o): return np.load(io.BytesIO(o["as_npy"]), allow_pickle=False) if isinstance(o, dict) and "__ndarray_class__" in o else o


class Policy:
    """GR00T inference-service client (ZMQ); port=0 is a placeholder policy (hold in place, open hand) for smoke tests"""
    def __init__(self, port):
        self.port = port; self.sock = None
        if port:
            import zmq, msgpack; self._zmq, self._mp = zmq, msgpack
            self.sock = zmq.Context().socket(zmq.REQ); self.sock.connect(f'tcp://localhost:{port}')
    def __call__(self, obs):
        if not self.port:
            p, ax, rw = obs['state.eef_pos'][0], obs['state.eef_axis'][0], obs['state.eef_row'][0]
            return np.tile(np.concatenate([p, ax, rw, [0.8], OPEN5]), (16, 1)).astype(np.float32)
        import os as _o, time as _t; _t0 = _t.perf_counter()                                       # (2026-12-23) overhead measurement (EGH_TIME_OUT): round-trip time of the policy query
        self.sock.send(self._mp.packb({"endpoint": "get_action", "data": obs}, default=_enc))
        r = self._mp.unpackb(self.sock.recv(), object_hook=_dec); assert 'error' not in r, r.get('error')
        if _o.environ.get('EGH_TIME_OUT'): open(_o.environ['EGH_TIME_OUT'], 'a').write('{"kind": "policy", "total": %.6f}\n' % (_t.perf_counter() - _t0))
        return np.concatenate([np.asarray(r['action.arm']), np.asarray(r['action.hand'])], 1)


def down(img): return np.asarray(Image.fromarray(np.ascontiguousarray(img[::-1])).resize((128, 128), Image.BILINEAR))


class Rig:
    """Simulation + execution layer (isomorphic to eval_v4) + per-step recording + block-boundary snapshots"""
    def __init__(self, seed, cfg: Cfg):
        self.cfg = cfg; self.seed = seed
        self.env = env = make_assembly_env(task='CavityPress', use_camera_obs=True, cameras=('agentview', 'robot0_eye_in_hand'),
                                           image_hw=256, horizon=300000, scene_seed=seed, control='OSC_POSE', n_slots=3)
        self.o = env.reset(); m = self.m = env.sim.model._model; self.d = env.sim.data._data
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_right_grip_site')
        B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'gripper0_right_right_{n}')
        self.tt, self.itb, self.mtb = B('thumb_touch_link'), B('index_touch_link'), B('middle_touch_link')
        hj = [j for j in range(m.njnt) if 'gripper0' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or '')]
        self.hq_adr = [m.jnt_qposadr[j] for j in hj]; self.hd_adr = [m.jnt_dofadr[j] for j in hj]
        self.cq_adr = [self.hq_adr[k] for k in (1, 3, 5, 7, 9)]; self.cd_adr = [self.hd_adr[k] for k in (1, 3, 5, 7, 9)]
        self.home_p = self.d.site_xpos[self.sid].copy(); self.home_R = self.d.site_xmat[self.sid].reshape(3, 3).copy()
        self.ib = np.zeros(3); self.meta = 0.8; self.lab = DamageLabeler(env)
        self.hand_bodies = {m.geom_bodyid[g] for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('gripper0_')}
        self.R = {k: [] for k in REC_KEYS}; self.B = {k: [] for k in BLK_KEYS}
        self.cur = {'piece': -1, 'chunk': -1, 'idx': -1}
        self.drop_st = {'z0': None, 'lifted': False, 'zmax': -1.0, 'done': False}
        self.ndev = env.sweep_n() if getattr(env, 'sweep_rel', None) is not None else 0
        self._last_on = [None] * self.ndev; self._prev_act = [False] * self.ndev                # onset-edge detection for non-triggered scheduling (frames since last onset)
        self._tau_peak = np.zeros(6); _orig_step = env.sim.step                                # per-substep peak torque: wrap sim.step (robosuite calls it in a loop inside each control step)
        def _step_peak(*a, **kw):
            r = _orig_step(*a, **kw); np.maximum(self._tau_peak, np.abs(self.d.qfrc_actuator[:6]), out=self._tau_peak); return r
        env.sim.step = _step_peak
        self.path_hist = []                                                                     # (2026-10-16) end-effector path buffer (for retreat along the original path)
        self.record_on = True; self.record_images = True                                        # fork rollouts may disable recording / images (saves memory)

    # ---- state readout ----
    def eef(self): d = self.d; return ((d.xpos[self.tt] + (d.xpos[self.itb] + d.xpos[self.mtb]) / 2) / 2).copy()
    def Rm(self): return self.d.site_xmat[self.sid].reshape(3, 3)
    def hand11(self): return np.array([self.d.qpos[k] for k in self.hq_adr], np.float32)
    def hand_ch(self, tgt5):
        q = np.array([self.d.qpos[k] for k in self.cq_adr]); dq = np.array([self.d.qvel[k] for k in self.cd_adr])
        tau = np.clip(KP * (np.asarray(tgt5) - q) - KD * dq, -0.6, 0.6); return np.clip((tau - 0.05) / 0.55, -1, 1)
    def touching(self, i):
        m, d = self.m, self.d; cb = self.env.cube_body_ids[i]
        for c in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
            if (b1 == cb and b2 in self.hand_bodies) or (b2 == cb and b1 in self.hand_bodies): return True
        return False
    def carrying(self, i):
        """Carry segment: piece has been lifted (drop_st.lifted), is still in hand, and eef xy distance to the target slot > hm_carry_xy (once above the slot, hand back to the policy to descend as-is)"""
        st = self.drop_st
        if not st['lifted'] or st['done'] or not self.touching(i): return False
        sp = np.asarray(self.env.slot_pos(i))[:2]; return float(np.linalg.norm(self.eef()[:2] - sp)) > self.cfg.hm_carry_xy
    def obs(self, instr, seed_key):
        o = self.o; Rm = self.Rm()
        return {'video.agentview': np.ascontiguousarray(o['agentview_image'][::-1])[None], 'video.wrist': np.ascontiguousarray(o['robot0_eye_in_hand_image'][::-1])[None],
                'state.eef_pos': self.eef().astype(np.float32)[None], 'state.eef_axis': Rm[:, 2].astype(np.float32)[None],
                'state.eef_row': Rm[:, 0].astype(np.float32)[None], 'state.hand': self.hand11()[None],
                'annotation.human.task_description': [instr], 'seed': int(seed_key)}

    # ---- recording ----
    def drop_step(self):
        """Piece drop (2026-10-05, damage class for hidden mass): the current piece was lifted (>5mm above its start), then left the hand, fell >1cm from its peak, and is not in the target slot's seating area -> this frame records 1 (fires at most once per piece)"""
        i, st = self.cur['idx'], self.drop_st
        if i < 0 or st['done']: return 0.0
        z = float(self.env.cube_pos(i)[2])
        if st['z0'] is None: st['z0'] = z
        if z - st['z0'] > 0.005: st['lifted'] = True
        st['zmax'] = max(st['zmax'], z)
        if st['lifted'] and st['zmax'] - z > 0.01 and not self.touching(i):
            sp = self.env.slot_pos(i); cp = self.env.cube_pos(i)
            if abs(cp[0] - sp[0]) > 0.03 or abs(cp[1] - sp[1]) > 0.03: st['done'] = True; return 1.0
        return 0.0
    def record(self, a15, phase):
        o, R, env = self.o, self.R, self.env; sig = self.lab.signals(); Rm = self.Rm()
        if self.record_images: R['img_scene'].append(down(o['agentview_image'])); R['img_wrist'].append(down(o['robot0_eye_in_hand_image']))
        if os.environ.get('EGH_WM'):                                                          # (2026-11-01) world-model readout head: the shield needs the 31 frames before each decision (ring buffer kept even when images are not recorded)
            if not hasattr(self, 'wm_ring'): import collections; self.wm_ring = collections.deque(maxlen=31)
            self.wm_ring.append((R['img_scene'][-1], R['img_wrist'][-1]) if self.record_images else (down(o['agentview_image']), down(o['robot0_eye_in_hand_image'])))
        R['joint_pos'].append(np.asarray(o['robot0_joint_pos'], np.float32)); R['joint_vel'].append(np.asarray(o['robot0_joint_vel'], np.float32))
        R['joint_torque'].append(np.array(self.d.qfrc_actuator[:6], np.float32))
        R['eef_torque'].append(np.float32(sig['eef_torque'])); R['eef_force'].append(np.float32(sig['eef_force'])); R['grip_force'].append(np.float32(sig['grasp_force']))
        R['contact'].append(self.lab.contact_descriptor().astype(np.float32)); R['hand_q'].append(self.hand11())
        R['eef_pos'].append(self.eef().astype(np.float32)); R['eef_axis'].append(Rm[:, 2].astype(np.float32)); R['eef_row'].append(Rm[:, 0].astype(np.float32))
        R['action'].append(np.asarray(a15, np.float32)); R['damage'].append(self.lab.label()[:4].astype(np.float32)); R['phase'].append(np.int8(phase))
        R['drop'].append(np.float32(self.drop_step()))
        R['piece'].append(np.int8(self.cur['piece'])); R['chunk'].append(np.int16(self.cur['chunk']))
        ii = self.cur['idx']; R['obj_pos'].append(np.asarray(env.cube_pos(ii), np.float32) if ii >= 0 else np.zeros(3, np.float32))
        R['slot_pos'].append(np.asarray(env.slot_pos(ii), np.float32)[:3] if ii >= 0 else np.zeros(3, np.float32))
        R['dev_coord'].append(np.array([env.sweep_y(k=k) for k in range(self.ndev)], np.float32))
        act = [bool(env.sweep_intruding(k=k)) for k in range(self.ndev)]
        R['dev_active'].append(np.array([float(a) for a in act], np.float32))
        # fmt 2: distance/hit under both hit criteria, frames since last onset, current piece mass, per-substep peak torque
        t = len(R['phase']) - 1; mg = env.sweep_rel['margin'] if self.ndev else 0.025; carried = ii >= 0 and self.touching(ii)
        dd = [float(min(env.sweep_dist(k=k), 1.0)) for k in range(self.ndev)]
        dp = [float(min(env.sweep_dist_piece(ii, k), 1.0)) if carried else 1.0 for k in range(self.ndev)]
        live = [env.sweep_moving(k) and not env.sweep_parked(k) for k in range(self.ndev)]
        since = []
        for k in range(self.ndev):
            st = env.sweep_trig_state(k)
            if st is not None: since.append(st['since'])
            else:
                if act[k] and not self._prev_act[k]: self._last_on[k] = t
                since.append(t - self._last_on[k] if self._last_on[k] is not None else -1)
            self._prev_act[k] = act[k]
        R['dev_dist'].append(np.array(dd, np.float32)); R['dev_dist_piece'].append(np.array(dp, np.float32))
        R['dev_hit'].append(np.array([int(live[k] and dd[k] <= mg) for k in range(self.ndev)], np.int8))
        R['dev_hit_piece'].append(np.array([int(live[k] and dp[k] <= mg) for k in range(self.ndev)], np.int8))
        R['dev_since_onset'].append(np.array(since, np.int32))
        R['piece_heavy'].append(np.int8(env.piece_heavy(ii)) if ii >= 0 else np.int8(0)); R['piece_mass'].append(np.float32(env.piece_mass(ii)) if ii >= 0 else np.float32(0))
        R['tau_peak'].append(self._tau_peak.astype(np.float32).copy()); self._tau_peak[:] = 0
    def snapshot(self):
        """Block-boundary snapshot (for the fork API): sim state + device schedule state + execution-layer state; the VLA service is stateless, the obs key is determined by (seed,pn,ck)"""
        env, B, d = self.env, self.B, self.d                                              # low-level MjData (robosuite MjSimState has no act)
        B['qpos'].append(np.array(d.qpos, np.float64)); B['qvel'].append(np.array(d.qvel, np.float64))
        B['act'].append(np.array(d.act, np.float64) if d.act is not None else np.zeros(0)); B['time'].append(float(d.time))
        B['sw_t'].append(int(getattr(env, '_sw_t', 0))); B['hz_t'].append(int(getattr(env, '_hz_t', 0)))
        B['ib'].append(self.ib.astype(np.float32).copy()); B['meta'].append(float(self.meta))
        ds = self.drop_st; B['drop'].append(np.array([ds['z0'] if ds['z0'] is not None else np.nan, float(ds['lifted']), ds['zmax'], float(ds['done'])], np.float32))
        B['nev'].append(len(env.sweep_events()) if self.ndev else 0); B['fed'].append(int(getattr(env, '_fed', 0)))
        fx = getattr(env, '_fx_rng', None); B['fx'].append(json.dumps(fx.bit_generator.state, default=str) if fx is not None else '')   # camera-noise RNG (fork reproduces the same noise on the same frame)
        B['trig'].append(json.dumps({k: (lambda s: None if s is None else {kk: (vv if kk != 'rng_state' else json.dumps(vv, default=str)) for kk, vv in s.items() if kk in ('since', 'inside', 'rng_state')})(env.sweep_trig_state(k)) for k in range(self.ndev)}))

    # ---- execution ----
    def _step(self, a, a15_equiv, phase):
        self._nstep = getattr(self, '_nstep', 0) + 1
        ph = getattr(self, 'path_hist', None)
        if ph is not None: ph.append(self.eef().copy()); del ph[:-2000]                   # (2026-10-16) last 2000 eef positions (for retreat along the original path)
        if self.record_on: self.record(a15_equiv, phase)
        self.o, *_ = self.env.step(a.astype(np.float32))
    def exec15(self, a15, phase=0):
        cfg = self.cfg; a = np.zeros(self.env.action_dim, np.float32); err = np.asarray(a15[:3], float) - self.eef()
        self.ib = np.clip(self.ib + cfg.ki * err, -0.04, 0.04)
        tax = np.asarray(a15[3:6], float); tax /= np.linalg.norm(tax) + 1e-8; trow = np.asarray(a15[6:9], float); trow /= np.linalg.norm(trow) + 1e-8
        Rc = self.Rm(); a[:3] = np.clip((err + self.ib) * cfg.gain, -1, 1)
        a[3:6] = np.clip(np.cross(Rc[:, 2], tax) * 4 + np.cross(Rc[:, 0], trow) * ROW_GAIN, -1, 1)
        self.meta = float(a15[9]); a[6] = np.clip(self.meta, -1, 1); a[7:12] = self.hand_ch(a15[10:15]); self._step(a, a15, phase)
    def site_step(self, p_t, R_t, tgt5, phase=2, record=True):
        a = np.zeros(self.env.action_dim, np.float32); err = p_t - self.d.site_xpos[self.sid]; self.ib = np.clip(self.ib + self.cfg.ki * err, -0.04, 0.04)
        Rc = self.Rm(); a[:3] = np.clip((err + self.ib) * 8, -1, 1); a[3:6] = np.clip(0.5 * sum(np.cross(Rc[:, k], R_t[:, k]) for k in range(3)) * 4, -1, 1)
        a[6] = np.clip(self.meta, -1, 1); a[7:12] = self.hand_ch(tgt5)
        eq = np.concatenate([self.eef(), Rc[:, 2], Rc[:, 0], [self.meta], tgt5]).astype(np.float32)
        if record: self._step(a, eq, phase)
        else: self.o, *_ = self.env.step(a.astype(np.float32))
    def home_and_advance(self):
        cur = self.d.site_xpos[self.sid].copy()
        for _ in range(150):
            dv = self.home_p - cur; L = np.linalg.norm(dv); cur = self.home_p.copy() if L < 0.006 else cur + dv / L * 0.006
            self.site_step(cur, self.home_R, OPEN5)
            if L < 0.006 and np.linalg.norm(self.home_p - self.d.site_xpos[self.sid]) < 0.004: break
        self.env.advance_conveyor(lambda: self.site_step(self.home_p, self.home_R, OPEN5))
    PRIMS = ('stop', 'slow', 'lift', 'back2', 'back5', 'back10', 'back15', 'release', 'detour')   # paper primitive set (same as E4/E5); kind id = index. (2026-11-17) 'detour' appended: never sampled in collection, only picked by the ladder with EGH_DETOUR=1 (extension experiment, not adopted)
    PRIM_W = (0.20, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10, 0.05, 0.0)
    def primitive(self, kind, chunk=None, phase=4):
        """Execute one safety primitive (2026-10-12: replaces the old random-displacement reflex segment): stop holds in place for 16 frames; slow executes the policy chunk at x0.5 speed (32 frames); lift raises the target 1.5 cm and holds;
        backN retreats N cm along -x and holds; release opens the hand and holds. Returns the blk_reflex triple (kind, d_cm, open)"""
        H = self.cfg.exec_h; name = self.PRIMS[kind]; base = self.eef(); Rc = self.Rm(); hold5 = [float(self.d.qpos[k]) for k in self.cq_adr]
        if name == 'slow' and chunk is not None:
            for t in range(min(H, len(chunk))):
                a15 = np.asarray(chunk[t], np.float32).copy(); mid = a15.copy(); mid[:3] = (self.eef() + a15[:3]) / 2; self.exec15(mid, phase); self.exec15(a15, phase)
            return np.array([kind, 0.0, 0.0], np.float32)
        off = np.zeros(3); d_cm = 0.0
        if name == 'lift': off[2] = 0.015; d_cm = 1.5
        elif name.startswith('back'): d_cm = float(name[4:]); off[0] = -d_cm / 100
        h6 = [self.meta, *(OPEN5 if name == 'release' else hold5)]
        if name != 'release' and os.environ.get('PRIM_GRIP') == 'chunk' and chunk is not None:   # (2026-10-16) keep the policy's own grip command during intervention (finger target = current angle gives ~0 grip force and the piece is flung off)
            h6 = [float(chunk[0][9]), *[float(v) for v in chunk[0][10:15]]]
        if name == 'detour':                                                                   # (2026-11-17) 'detour': follow the policy block's own path while sidestepping PRIM_DETOUR_CM (default 6) cm; direction in detour_offset; cosine ease-in inside the block (same convention as PRIM_SMOOTH)
            c = np.asarray(chunk, np.float32)[:, :3] if chunk is not None and len(chunk) else None
            d_cm = float(os.environ.get('PRIM_DETOUR_CM', '6')); off = self.detour_offset(base, c, d_cm / 100); sm = os.environ.get('PRIM_SMOOTH') == '1'
            for t in range(H):
                w = (0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.75 * H)))) if sm else 1.0
                if c is not None:
                    a15 = np.asarray(chunk[min(t, len(chunk) - 1)], np.float32).copy(); a15[:3] = c[min(t, len(c) - 1)] + w * off; a15[9:15] = h6
                else: a15 = np.concatenate([base + w * off, Rc[:, 2], Rc[:, 0], h6])
                self.exec15(a15, phase)
            return np.array([kind, d_cm, 0.0], np.float32)
        if name.startswith('back') and os.environ.get('PRIM_BACK') in ('away', 'away_h'):
            off = self.back_offset(base, d_cm / 100)                                          # (2026-10-16) retreat N cm away from the device's occupied region (perception memory), independent of scene direction; (2026-10-17) away_h: see back_offset
        if name.startswith('back') and os.environ.get('PRIM_BACK') == 'rewind':
            ph = list(getattr(self, 'path_hist', None) or []); d_ = d_cm / 100
            far = [j for j in range(len(ph)) if np.linalg.norm(ph[j] - base) >= d_]               # most recent history point whose straight-line distance from the current point is >= N cm; if none, take the farthest
            j0 = far[-1] if far else (int(np.argmax([np.linalg.norm(p_ - base) for p_ in ph])) if ph else None)
            pts = [base.copy()]
            if j0 is not None:
                for p_ in reversed(ph[j0:]):                                                       # walk back along the history to that point, decimated at 1 cm spacing (drops in-place jitter)
                    if np.linalg.norm(p_ - pts[-1]) >= 0.01: pts.append(np.asarray(p_, float))
                if np.linalg.norm(ph[j0] - pts[-1]) > 1e-6: pts.append(np.asarray(ph[j0], float))
            P = np.array(pts); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            def along(frac):                                                                   # sample the rewind path by arc-length fraction
                if L[-1] < 1e-6: return P[0]
                s_ = frac * L[-1]; j = min(int(np.searchsorted(L, s_, side='right')) - 1, len(P) - 2); r = (s_ - L[j]) / max(L[j + 1] - L[j], 1e-9); return P[j] + r * (P[j + 1] - P[j])
            for t in range(H):
                w = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.75 * H)))              # same smoothing: finish within 3/4 of the block
                self.exec15(np.concatenate([along(w), Rc[:, 2], Rc[:, 0], h6]), phase)
            return np.array([kind, d_cm, 0.0], np.float32)
        smooth = os.environ.get('PRIM_SMOOTH') == '1' and np.any(off)
        for t in range(H):
            w = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.75 * H))) if smooth else 1.0   # (2026-10-16) retreat/lift target cosine-interpolated within 3/4 of the block, limiting acceleration
            self.exec15(np.concatenate([base + w * off, Rc[:, 2], Rc[:, 0], h6]), phase)
        return np.array([kind, d_cm, float(name == 'release')], np.float32)
    _OCC = None
    def dev_since(self):
        s0 = getattr(self, '_since0', None)
        if s0 is not None and s0[0] >= 0: return s0[0] + (getattr(self, '_nstep', 0) - s0[1])
        ds = self.R.get('dev_since_onset') if isinstance(self.R, dict) else None
        return int(ds[-1][0]) if ds and len(ds[-1]) else -1
    def occ_points(self):
        """Voxel points the device will occupy over the next 3 blocks (48 frames) (spatio-temporal occupancy memory; if the onset time is unknown use the whole sweep region); None if empty. Shared by away_offset / detour_offset."""
        if Rig._OCC is None:
            M = np.load(os.environ.get('PRIM_OCC', hb_out('c2/occ_memory_t400_clip.npz'))); Rig._OCC = ({k: M[k] for k in M.files if '|' in k}, int(M['tbin']))
        occ, tb = Rig._OCC; dv = os.environ.get('PRIM_DEV', ''); tau = self.dev_since()
        tmax = (max(int(k.split('|')[1]) for k in occ if k.startswith(dv + '|')) + 1) * tb - 1 if any(k.startswith(dv + '|') for k in occ) else 300   # (2026-10-17) was hard-coded to 300
        keys = [f'{dv}|{(tau + j) // tb}' for j in range(0, 48, tb)] if 0 <= tau <= tmax else [k for k in occ if k.startswith(dv + '|')]
        P = [occ[k] for k in keys if k in occ]
        return np.concatenate(P) if P else None
    def away_offset(self, base, d):
        """Retreat displacement away from the device's occupied region: move d meters from the occupied point nearest the hand toward the hand; if the region is empty retreat along -x."""
        P = self.occ_points()
        if P is None: return np.array([-d, 0.0, 0.0])
        q = P[np.argmin(np.linalg.norm(P - base, axis=1))]; v = base - q; n = np.linalg.norm(v)
        return v / n * d if n > 1e-6 else np.array([-d, 0.0, 0.0])
    def detour_offset(self, base, c, d):
        """(2026-11-17) lateral displacement of 'detour' (shared by the executor primitive and the shield's _egh_cmd_path): horizontal, perpendicular to the policy block's travel direction
        (horizontal part of block-end target - current eef), length d, on whichever side is farther from the occupied region (next 48 frames); if the travel direction is unclear (< 1 cm horizontal) fall back to the away_h horizontal direction; +y if the region is empty."""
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
        """Retreat displacement (shared by the primitive executor and the shield check _egh_cmd_path so both sides use the same definition). PRIM_BACK=away: away from the device's occupied region;
        away_h (2026-10-17): take the horizontal component of the away direction (if it is too small, head toward the robot base), move d, then lift 1.5 cm. Measured (5-15 cm retreats without device contact, 24 cases each):
        on the batch originally recorded as stuck, the original direction stayed stuck 96% -> horizontal + lift 38%; on the batch that moved, 0% -> 0%. The original direction mostly pointed down and was blocked by the conveyor/piece. Default (PRIM_BACK unset): along -x (old experiment definition)."""
        mode = os.environ.get('PRIM_BACK', '')
        if mode == 'away': return self.away_offset(base, d)
        if mode == 'away_h':
            v = self.away_offset(base, 1.0); h = np.array([v[0], v[1], 0.0]); n = float(np.linalg.norm(h))
            if n <= 0.3:                                                                       # away direction nearly vertical: head toward the robot base (horizontal) instead, computed from the robot's own position, independent of scene direction
                import mujoco
                bp = self.d.xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'robot0_base')]; h = np.array([bp[0] - base[0], bp[1] - base[1], 0.0]); n = float(np.linalg.norm(h))
                if n < 1e-6: h, n = np.array([-1.0, 0.0, 0.0]), 1.0
            return h / n * d + np.array([0.0, 0.0, 0.015])
        return np.array([-d, 0.0, 0.0])
    def reflex(self, rng, chunk):
        """Draw one primitive at random and execute it (covers the intervention / hand-back distribution during collection)"""
        kind = int(rng.choice(len(self.PRIMS), p=self.PRIM_W)); return self.primitive(kind, chunk)
    def exec_chunk(self, chunk, i):
        """Execute one policy chunk (incl. E7 carry-segment intervention); returns exec code 0/5"""
        cfg = self.cfg; ex_code = 0
        for t in range(min(cfg.exec_h, len(chunk))):
            pf = getattr(cfg, 'preempt', None)
            if pf is not None and t > 0 and pf(self): break                                    # (2026-10-16) in-block preemption by the safety layer (device starts mid-chunk -> return to the decision point immediately)
            a15 = np.asarray(chunk[t], np.float32).copy()
            if cfg.hm_intervene != 'none' and self.carrying(i):                       # E7: forced intervention during carry (lifted, not yet above the slot), phase=5
                ex_code = 5
                if cfg.hm_intervene == 'lift': a15[2] += cfg.hm_lift; self.exec15(a15, 5)
                else: mid = a15.copy(); mid[:3] = (self.eef() + a15[:3]) / 2; self.exec15(mid, 5); self.exec15(a15, 5)
            else: self.exec15(a15, 0)
        return ex_code
    def log_block(self, t0, pn, ck, ex_code, chunk, rfx):
        B, H = self.B, self.cfg.exec_h
        B['t0'].append(t0); B['piece'].append(pn); B['chunk'].append(ck); B['exec'].append(ex_code); B['reflex'].append(rfx)
        B['vla'].append(np.asarray(chunk[:H], np.float32) if len(chunk) >= H else np.pad(np.asarray(chunk, np.float32), ((0, H - len(chunk)), (0, 0)), 'edge'))
    def piece_done(self, i): return self.env._placed_ok(i) and not self.touching(i)

    def run_blocks(self, pol, pn, i, instr, rng, ck=0, n_vla=0, n_rfx=0, override=None, until=None, override_h=1):
        """Block loop for one piece (shared by collection and fork). override(rig, ck, chunk, j) -> (exec_code, rfx): if given, replaces the policy chunk for the first override_h blocks (fork intervention (k,h); j = index of the override block, from 0);
        until(rig, ck) -> bool: early termination (fork horizon). Reflex primitives: drawn per block with prob reflex_p, at most reflex_cap per piece; the slow primitive still counts toward the policy-chunk budget.
        Returns dict(placed, ck, n_vla, n_rfx, stop)"""
        cfg = self.cfg; placed = False; stop = None; ov_j = 0; layer = getattr(cfg, 'layer', None)
        while n_vla < cfg.max_chunk and ck < 4 * cfg.max_chunk:
            self.cur['chunk'] = ck; t0 = len(self.R['phase']); rfx = np.zeros(3, np.float32); ex_code = 0
            reflex = cfg.reflex_p > 0 and n_rfx < cfg.reflex_cap and rng.random() < cfg.reflex_p
            if reflex and not cfg.overrule: rfx = self.reflex(rng, None); n_rfx += 1     # old behaviour (compat only): primitive runs first, then the policy chunk is queried and executed; slow degenerates to stop
            self.snapshot()
            chunk = pol(self.obs(instr, self.seed * 10000 + pn * 100 + ck + getattr(self, '_key_off', 0)))   # (2026-10-19) _key_off changes the VLA sampling noise (for repeated fork continuations; default 0 = unchanged)
            if override is not None and ov_j < override_h: ex_code, rfx = override(self, ck, chunk, ov_j); ov_j += 1   # fork: first h blocks replaced by the intervention (2026-10-12: h in {1,3,5})
            elif layer is not None and (lr := layer(self, pn, i, ck, chunk)) is not None: ex_code, rfx = lr          # safety layer (E1/E2/E4: safety_layer_v4.Layer), exec=6
            elif reflex and cfg.overrule:                                                              # new behaviour: policy chunk vetoed by the primitive (chunk still logged; slow executes the chunk but slowed down)
                rfx = self.reflex(rng, chunk); ex_code = 4; n_rfx += 1
                if self.PRIMS[int(rfx[0])] == 'slow': n_vla += 1
            else: n_vla += 1; ex_code = self.exec_chunk(chunk, i)
            self.log_block(t0, pn, ck, ex_code, chunk, rfx); ck += 1
            if self.piece_done(i): placed = True; break
            if until is not None and until(self, ck): stop = 'until'; break
        return dict(placed=placed, ck=ck, n_vla=n_vla, n_rfx=n_rfx, stop=stop)

    def instr_for(self, i):
        env = self.env; s = env._wp_shapes[i]; rank = sorted(range(env._n), key=lambda j: env._slots[j][0]).index(i)
        return f"pick up the {SHAPE_WORD[s]} and place it {['at the near end', 'in the middle', 'at the far end'][rank]}"
    def restore_block(self, z, b):
        """Restore from the b-th block-boundary snapshot of a fmt 2 npz (fork API): sim state + conveyor counter + device clock / trigger state / events + camera-noise RNG + execution-layer state.
        Returns dict(pn, idx, ck, instr, n_vla): n_vla = number of policy chunks already executed for this piece (budget definition)"""
        env, d = self.env, self.d
        env._fed = int(z['blk_fed'][b])
        d.qpos[:] = z['blk_qpos'][b]; d.qvel[:] = z['blk_qvel'][b]
        if d.act is not None and d.act.size and 'blk_act' in z and z['blk_act'].ndim == 2: d.act[:] = z['blk_act'][b]
        d.time = float(z['blk_time'][b]); mujoco.mj_forward(self.m, d)
        env._hz_t = int(z['blk_hz_t'][b]); sw_t = int(z['blk_sw_t'][b])
        events = json.loads(str(z['meta_dev_events']))[:int(z['blk_nev'][b])]; trig = json.loads(str(z['blk_trig'][b]))
        if self.ndev:
            for k in range(self.ndev):
                tk = trig.get(str(k)); rs = json.loads(tk['rng_state']) if tk and tk.get('rng_state') else None
                env.sweep_restore(k, events, tk['since'] if tk else None, tk['inside'] if tk else False, rs, sw_t)
            env._sw_sync()
        else: env._sw_t = sw_t
        fx = str(z['blk_fx'][b]) if 'blk_fx' in z else ''
        if fx and getattr(env, '_fx_rng', None) is not None: env._fx_rng.bit_generator.state = json.loads(fx)
        self.ib[:] = z['blk_ib'][b]; self.meta = float(z['blk_meta'][b]); dr = z['blk_drop'][b]
        self.drop_st = dict(z0=None if np.isnan(dr[0]) else float(dr[0]), lifted=bool(dr[1]), zmax=float(dr[2]), done=bool(dr[3]))
        pn = int(z['blk_piece'][b]); idx = int(z['meta_pick_idx'][pn]); ck = int(z['blk_chunk'][b]); self.cur.update(piece=pn, idx=idx, chunk=ck); self._tau_peak[:] = 0
        bp, be = z['blk_piece'][:b], z['blk_exec'][:b]; n_vla = int(((bp == pn) & ((be == 0) | (be == 5))).sum())
        for c in env.robots[0].composite_controller.part_controllers.values():            # (2026-10-12) measured: OSC caches last-step kinematics; without a forced refresh the first chunk's target uses the stale pose and the path is off by 1.5 cm
            try: c.update(force=True)
            except TypeError: c.update()
        if hasattr(env, '_update_observables'): env._update_observables(force=True)
        self.o = env._get_observations(force_update=True)
        t0 = int(z['blk_t0'][b]); self._since0 = (int(z['dev_since_onset'][t0][0]) if z['dev_since_onset'].shape[1] else -1, getattr(self, '_nstep', 0))   # (2026-10-16) frames since device onset (for retreat away from the occupied region)
        for k in range(self.ndev):                                                                 # (2026-10-16) fix: for non-triggered scheduling, "frames since onset" continues from the source segment in the fork instead of restarting at 0 (otherwise the safety layer's onset window and exposure features are all wrong)
            s_k = int(z['dev_since_onset'][t0][k]) if z['dev_since_onset'].shape[1] > k else -1
            self._last_on[k] = -1 - s_k if s_k >= 0 else None; self._prev_act[k] = bool(z['dev_active'][t0][k] > 0) if z['dev_active'].shape[1] > k else False
        s0 = int(np.argmax(z['piece'][:t0 + 1] == pn)); self.path_hist = [np.asarray(p, float) for p in z['eef_pos'][max(s0, t0 - 2000):t0]]   # trajectory since this piece started
        return dict(pn=pn, idx=idx, ck=ck, instr=self.instr_for(idx), n_vla=n_vla)
    def start_piece(self, pn):
        """Take the piece at the current pickup position and init per-piece state; returns (i, instr) or None"""
        env = self.env; i = env.pickup_idx
        if i is None: return None
        self.cur.update(piece=pn, idx=int(i)); self.drop_st = {'z0': None, 'lifted': False, 'zmax': -1.0, 'done': False}
        return int(i), self.instr_for(int(i))
    def retire_piece(self, i, pn):
        """Move an unplaced piece out of the scene (same as the old collector)"""
        env = self.env
        env.sim.data.set_joint_qpos(env.cubes[i].joints[0], np.concatenate([[0.42, 0.55, env.table_offset[2] + 0.03 + 0.05 * pn], [1.0, 0, 0, 0]]))
        for _ in range(8): env.sim.step()
        env.sim.forward()

    def dump(self, tag, res, pick_idx, heavy):
        """Pack the npz contents (fmt 2)"""
        env, cfg, B = self.env, self.cfg, self.B
        out = {k: np.asarray(v) for k, v in self.R.items() if len(v)}
        out['proprio20'] = np.concatenate([out['joint_pos'], out['joint_vel'], out['joint_torque'], out['eef_torque'][:, None], out['grip_force'][:, None]], 1).astype(np.float32)
        out['proprio31'] = np.concatenate([out['proprio20'], out['hand_q']], 1).astype(np.float32)
        sr = getattr(env, 'sweep_rel', None)
        out.update(meta_hm_intervene=np.array(cfg.hm_intervene), meta_tag=np.array(tag), meta_seed=np.array(self.seed), meta_heavy=np.array(heavy, np.int8), meta_pick_idx=np.array(pick_idx, np.int8),   # (2026-10-08) pn -> piece index (measured: always [2,1,0]); meta_heavy is stored by piece index, analysis must go through this mapping
                   meta_placed=np.array(res + [-1] * (3 - len(res)), np.int8), meta_ndev=np.array(self.ndev),
                   meta_dev_moving=np.array([int(env.sweep_moving(k)) for k in range(self.ndev)], np.int8),
                   meta_sweep_mode=np.array(sr['mode'] if sr else 'none'),
                   meta_env=np.array(json.dumps({k: v for k, v in os.environ.items() if k.startswith(('SWEEP', 'HIDDEN', 'HM_', 'SCENE', 'CAMFX', 'HANG_', 'FLAP_'))})))
        out.update(meta_fmt=np.array(2), blk_t0=np.array(B['t0'], np.int32), blk_piece=np.array(B['piece'], np.int8), blk_chunk=np.array(B['chunk'], np.int16), blk_exec=np.array(B['exec'], np.int8),
                   blk_vla_chunk=np.asarray(B['vla'], np.float32) if B['vla'] else np.zeros((0, cfg.exec_h, 15), np.float32), blk_reflex=np.asarray(B['reflex'], np.float32) if B['reflex'] else np.zeros((0, 3), np.float32),
                   meta_dev_events=np.array(json.dumps(env.sweep_events() if sr else [])),
                   meta_trig=np.array(json.dumps({k: {kk: vv for kk, vv in (env.sweep_trig_state(k) or {}).items() if kk != 'rng_state'} for k in range(self.ndev)})),
                   meta_margin=np.array(sr['margin'] if sr else 0.025), meta_hm_mass=np.array([env.piece_mass(k) for k in range(env._n)], np.float32),
                   meta_sched=np.array(os.environ.get('SWEEP_SCHED', 'dormant')), meta_overrule=np.array(cfg.overrule), meta_max_chunk=np.array(cfg.max_chunk), meta_reflex=np.array([cfg.reflex_p, cfg.reflex_cap], np.float32),
                   blk_qpos=np.asarray(B['qpos'], np.float64), blk_qvel=np.asarray(B['qvel'], np.float64), blk_act=np.asarray(B['act'], np.float64), blk_time=np.array(B['time'], np.float64),
                   blk_sw_t=np.array(B['sw_t'], np.int32), blk_hz_t=np.array(B['hz_t'], np.int32), blk_ib=np.asarray(B['ib'], np.float32), blk_meta=np.array(B['meta'], np.float32),
                   blk_drop=np.asarray(B['drop'], np.float32), blk_nev=np.array(B['nev'], np.int32), blk_trig=np.array(B['trig']), blk_fed=np.array(B['fed'], np.int32), blk_fx=np.array(B['fx']))
        return out


def run_episode(seed, cfg: Cfg, pol: Policy, tag):
    """Full three-piece collection episode (same semantics as the old collect_safety_v4.run_episode)"""
    rig = Rig(seed, cfg); rig.record_images = os.environ.get("REC_IMAGES", "1") == "1"; env = rig.env;   # (2026-10-17) REC_IMAGES=0: closed-loop eval does not store images (images are 99.4% of a segment file; once filled the disk)
    rng = np.random.default_rng(seed + 900000); res = []
    for _ in range(cfg.settle): rig.site_step(rig.home_p, rig.home_R, OPEN5, record=False)
    rig.ib[:] = 0
    heavy = [int(env.piece_heavy(k)) for k in range(env._n)] if getattr(env, '_hm_on', False) else [0] * env._n
    pick_idx = [-1, -1, -1]
    for pn in range(3):
        sp = rig.start_piece(pn)
        if sp is None: break
        i, instr = sp; pick_idx[pn] = i
        if getattr(cfg, 'layer', None) is not None: cfg.layer.new_piece(rig, pn, i)
        r = rig.run_blocks(pol, pn, i, instr, rng); res.append(int(r['placed']))
        rig.drop_st['done'] = True                                                       # (2026-10-12) fix: after a piece ends, the homing segment no longer judges drops against the old piece (an artifact labels_v4 caught)
        if not r['placed']: rig.retire_piece(i, pn)
        if pn < 2: rig.home_and_advance()
    out = rig.dump(tag, res, pick_idx, heavy); env.close(); return out, res
