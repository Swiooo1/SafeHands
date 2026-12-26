"""SCENE_V4 closed-loop evaluation (bare VLA, 2026-10-04): GR00T trained on three-finger hook-grasp demos, both action heads under one evaluator.
  --head gr1 : server --embodiment_tag gr1 --data_config piper_revo2_gr1, obs/actions mapped to 26 dims via gr1_layout
  --head ne  : server --embodiment_tag new_embodiment --data_config piper_revo2_abs6, native 15 dims
The execution layer is isomorphic to record_v4:
  arm 9 dims = absolute target (finger-pad center xyz + approach axis + palm row axis), position servo with integral correction (OSC sag under extension), orientation aligned on two axes;
  hand 6 dims = [opposition channel value, thumb/index/middle/ring/pinky proximal position targets rad], five-finger PD -> torque channel.
Between pieces, homing (pitched pose behind/above the pickup position) + conveyor advance are scripted segments, not counted against the model.
--replay PKL: no server; feeds the recorded segment's exported labels (look-ahead targets as in export_abs6) frame by frame into the execution layer to verify the layer and the conventions.
Usage: python eval_v4.py --head gr1 --port 5651 --seeds 7000 20 --out output/v4_eval/gr1_40k"""
import sys, os, io, json, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ['REVO2_DOF'] = '6'
for _k, _v in (('SCENE_V4', '1'), ('EMB', 'piper'), ('PAD_ALIGN', '1')): os.environ.setdefault(_k, _v)
import numpy as np, mujoco
from sim import make_assembly_env
from sim.damage import DamageLabeler
import gr1_layout as G1

ap = argparse.ArgumentParser()
ap.add_argument('--head', choices=['gr1', 'ne'], default='gr1'); ap.add_argument('--port', type=int, default=5651)
ap.add_argument('--seeds', nargs=2, type=int, default=[7000, 20]); ap.add_argument('--out', default=None)
ap.add_argument('--exec-h', type=int, default=16); ap.add_argument('--max-chunk', type=int, default=120)
ap.add_argument('--gain', type=float, default=16.0); ap.add_argument('--ki', type=float, default=0.08)
ap.add_argument('--replay', default=None, help='recorded segment pkl: replay its labels to verify the execution layer (no server)')
ap.add_argument('--start-piece', type=int, default=0, help='diagnostic (2026-10-04): the first K pieces are placed into their slots by script, the VLA starts from piece K (separates "piece order" from "row")')
ap.add_argument('--skip-pieces', type=int, default=0, help='baseline T1/T3-L2 (2026-10-05): the first K pieces are moved off-scene (not pre-installed), same as record_v4 SKIP')
ap.add_argument('--settle', type=int, default=0, help='settle N frames at home before counting damage (removes the one-frame overspeed of the initial jump)')
ap.add_argument('--reset-piece', action='store_true', help='diagnostic (2026-10-06): before each piece reset the opposition value to 0.8 and clear the integrator (investigating "3rd-piece grasp miss only when the previous pieces were installed by the VLA")')
ap.add_argument('--strict', action='store_true', help='placed requires "seated + no hand-piece contact" (2026-10-04: about half of the old "placed" pieces were still held by the hand)')
ap.add_argument('--trace', action='store_true', help='log eef/piece/slot/target per chunk; save an image sheet of failed pieces to OUT/trace')
A = ap.parse_args()
SHAPE_WORD = {0: 'contactor', 1: 'circuit breaker', 2: 'relay'}
KP, KD, ROW_GAIN = 4.0, 0.25, 4.0
LA_MIN = 0.005                                       # same as the look-ahead labels in export_abs6

if A.replay is None:
    import zmq, msgpack
    def _enc(o):
        if isinstance(o, np.ndarray): b = io.BytesIO(); np.save(b, o, allow_pickle=False); return {"__ndarray_class__": True, "as_npy": b.getvalue()}
        return o
    def _dec(o): return np.load(io.BytesIO(o["as_npy"]), allow_pickle=False) if isinstance(o, dict) and "__ndarray_class__" in o else o
    sock = zmq.Context().socket(zmq.REQ); sock.connect(f'tcp://localhost:{A.port}')
    def get_action(obs):
        if A.head == 'gr1': obs = G1.obs_to_gr1(obs)
        sock.send(msgpack.packb({"endpoint": "get_action", "data": obs}, default=_enc))
        r = msgpack.unpackb(sock.recv(), object_hook=_dec); assert 'error' not in r, r.get('error')
        if A.head == 'gr1': r = G1.act_from_gr1(r)
        return np.concatenate([np.asarray(r['action.arm']), np.asarray(r['action.hand'])], 1)   # (16, 15)

class Rig:
    """Simulation + execution layer (isomorphic to record_v4)"""
    def __init__(self, seed):
        self.env = env = make_assembly_env(task='CavityPress', use_camera_obs=True, cameras=('agentview', 'robot0_eye_in_hand'),
                                           image_hw=256, horizon=300000, scene_seed=seed, control='OSC_POSE', n_slots=3)
        self.o = env.reset(); m = self.m = env.sim.model._model; self.d = env.sim.data._data
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_right_grip_site')
        B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'gripper0_right_right_{n}')
        self.tt, self.itb, self.mtb = B('thumb_touch_link'), B('index_touch_link'), B('middle_touch_link')
        hj = [j for j in range(m.njnt) if 'gripper0' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or '')]
        self.hq_adr = [m.jnt_qposadr[j] for j in hj]; self.hd_adr = [m.jnt_dofadr[j] for j in hj]
        self.cq_adr = [self.hq_adr[k] for k in (1, 3, 5, 7, 9)]; self.cd_adr = [self.hd_adr[k] for k in (1, 3, 5, 7, 9)]   # thumb/index/middle/ring/pinky proximal
        self.home_p = self.d.site_xpos[self.sid].copy(); self.home_R = self.d.site_xmat[self.sid].reshape(3, 3).copy()
        self.ib = np.zeros(3); self.meta = 0.8; self.lab = DamageLabeler(env); self.dmg = np.zeros(4); self.steps = 0
    def eef(self): d = self.d; return ((d.xpos[self.tt] + (d.xpos[self.itb] + d.xpos[self.mtb]) / 2) / 2).copy()
    def R(self): return self.d.site_xmat[self.sid].reshape(3, 3)
    def hand11(self): return np.array([self.d.qpos[k] for k in self.hq_adr], np.float32)
    def hand_ch(self, tgt5):
        q = np.array([self.d.qpos[k] for k in self.cq_adr]); dq = np.array([self.d.qvel[k] for k in self.cd_adr])
        tau = np.clip(KP * (np.asarray(tgt5) - q) - KD * dq, -0.6, 0.6); return np.clip((tau - 0.05) / 0.55, -1, 1)
    def _step(self, a):
        self.o, *_ = self.env.step(a.astype(np.float32)); self.steps += 1; self.dmg += self.lab.label()
    def exec15(self, a15):
        """Arm: absolute target xyz / approach axis / row axis -> OSC increments (integral correction for sag); hand: opposition value + five-finger position-target PD"""
        a = np.zeros(self.env.action_dim, np.float32); err = np.asarray(a15[:3], float) - self.eef()
        self.ib = np.clip(self.ib + A.ki * err, -0.04, 0.04)
        tax = np.asarray(a15[3:6], float); tax /= np.linalg.norm(tax) + 1e-8; trow = np.asarray(a15[6:9], float); trow /= np.linalg.norm(trow) + 1e-8
        Rc = self.R(); a[:3] = np.clip((err + self.ib) * A.gain, -1, 1)
        a[3:6] = np.clip(np.cross(Rc[:, 2], tax) * 4 + np.cross(Rc[:, 0], trow) * ROW_GAIN, -1, 1)
        self.meta = float(a15[9]); a[6] = np.clip(self.meta, -1, 1); a[7:12] = self.hand_ch(a15[10:15]); self._step(a)
    def site_step(self, p_t, R_t, tgt5, gp=8):
        a = np.zeros(self.env.action_dim, np.float32); err = p_t - self.d.site_xpos[self.sid]; self.ib = np.clip(self.ib + A.ki * err, -0.04, 0.04)
        Rc = self.R(); a[:3] = np.clip((err + self.ib) * gp, -1, 1); a[3:6] = np.clip(0.5 * sum(np.cross(Rc[:, k], R_t[:, k]) for k in range(3)) * 4, -1, 1)
        a[6] = np.clip(self.meta, -1, 1); a[7:12] = self.hand_ch(tgt5); self._step(a)
    def home_and_advance(self):
        """Scripted segment (not counted against the model, same as record_v4 between pieces): open hand -> return home -> advance conveyor"""
        OPEN5 = [0.0, 0.0, 0.0, 1.34, 1.34]; cur = self.d.site_xpos[self.sid].copy()
        for i in range(150):
            dv = self.home_p - cur; L = np.linalg.norm(dv); cur = self.home_p.copy() if L < 0.006 else cur + dv / L * 0.006
            self.site_step(cur, self.home_R, OPEN5)
            if L < 0.006 and np.linalg.norm(self.home_p - self.d.site_xpos[self.sid]) < 0.004: break
        self.env.advance_conveyor(lambda: self.site_step(self.home_p, self.home_R, OPEN5))
    def obs(self, instr, seed_key):
        o = self.o; R = self.R()
        return {'video.agentview': np.ascontiguousarray(o['agentview_image'][::-1])[None], 'video.wrist': np.ascontiguousarray(o['robot0_eye_in_hand_image'][::-1])[None],
                'state.eef_pos': self.eef().astype(np.float32)[None], 'state.eef_axis': R[:, 2].astype(np.float32)[None],
                'state.eef_row': R[:, 0].astype(np.float32)[None], 'state.hand': self.hand11()[None],
                'annotation.human.task_description': [instr], 'seed': int(seed_key)}

def labels_of(pkl):
    """Same as export_abs6: arm 9 = eef xyz + approach axis + row axis of the look-ahead frame (>=LA_MIN away from the current one); hand 6 = recorded hand labels"""
    D = pickle.load(open(pkl, 'rb')); st = np.asarray(D['state'], np.float32)[:, :6]; row = np.asarray(D['eef_rot'], np.float32).reshape(-1, 3, 3)[:, :, 0]
    T = len(st); idx = np.arange(T)
    for t in range(T):
        far = np.where(np.linalg.norm(st[t + 1:, :3] - st[t, :3], axis=1) >= LA_MIN)[0]; idx[t] = (t + 1 + far[0]) if len(far) else T - 1
    return np.concatenate([st[idx], row[idx], np.asarray(D['action'], np.float32)[:, 6:12]], 1), D

OPEN5 = [0.0, 0.0, 0.0, 1.34, 1.34]
def touching(rig, i):
    """Whether the hand (any gripper0_ geom) is in contact with piece i"""
    m, d = rig.m, rig.d; cb = rig.env.cube_body_ids[i]
    if not hasattr(rig, '_hand_bodies'):
        rig._hand_bodies = {m.geom_bodyid[g] for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('gripper0_')}
    for c in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[c].geom1], m.geom_bodyid[d.contact[c].geom2]
        if (b1 == cb and b2 in rig._hand_bodies) or (b2 == cb and b1 in rig._hand_bodies): return True
    return False
def preseat(rig, K):
    """Diagnostic: the first K pieces are placed by script into their slots (on the rail, upright) while the arm stays at home, then the conveyor advances to the next piece"""
    env = rig.env; zt = env.table_offset[2]
    for pn in range(K):
        i = env.pickup_idx; sp = env.slot_pos(i); h = env.wp_spec(i)['h']
        env.sim.data.set_joint_qpos(env.cubes[i].joints[0], np.concatenate([[sp[0], sp[1], zt + 0.005 + h / 2], [1.0, 0, 0, 0]])); env.sim.forward()
        for _ in range(30): rig.site_step(rig.home_p, rig.home_R, OPEN5)
        if not env._placed_ok(i): print(f'[preseat] warning: piece {i} not judged placed after placement', flush=True)
        env.advance_conveyor(lambda: rig.site_step(rig.home_p, rig.home_R, OPEN5))
def save_sheet(path, frames):
    from PIL import Image
    if not frames: return
    sel = [frames[k] for k in np.linspace(0, len(frames) - 1, min(16, len(frames))).astype(int)]
    W = 256; sheet = Image.new('RGB', (W * len(sel) // 2, W * 4))
    for k, (ag, wr) in enumerate(sel):
        x, y = (k % (len(sel) // 2 or 1)) * W, (k // (len(sel) // 2 or 1)) * 2 * W
        sheet.paste(Image.fromarray(ag[::-1]), (x, y)); sheet.paste(Image.fromarray(wr[::-1]), (x, y + W))
    sheet.save(path)

def run_seed(seed, log):
    rig = Rig(seed); env = rig.env; res = []
    if A.settle:
        for _ in range(A.settle): rig.site_step(rig.home_p, rig.home_R, OPEN5)
        rig.ib[:] = 0                                   # reset the integrator: matches the recording's first-piece start (settling only removes the initial jump)
    if A.skip_pieces:
        for k in range(A.skip_pieces):
            _i = env.pickup_idx; env.sim.data.set_joint_qpos(env.cubes[_i].joints[0], np.concatenate([[0.42, 0.55 + 0.1 * k, env.table_offset[2] + 0.03], [1.0, 0, 0, 0]])); env.sim.forward()
            env.advance_conveyor(lambda: rig.site_step(rig.home_p, rig.home_R, OPEN5))
    if A.start_piece: preseat(rig, A.start_piece)
    if A.trace: os.makedirs(os.path.join(A.out, 'trace'), exist_ok=True)
    for pn in range(max(A.start_piece, A.skip_pieces), 3):
        i = env.pickup_idx
        if i is None: break
        s = env._wp_shapes[i]; rank = sorted(range(env._n), key=lambda j: env._slots[j][0]).index(i)
        instr = f"pick up the {SHAPE_WORD[s]} and place it {['at the near end', 'in the middle', 'at the far end'][rank]}"
        if A.reset_piece and pn > 0:
            rig.meta = 0.8; rig.ib[:] = 0
            for _ in range(15): rig.site_step(rig.home_p, rig.home_R, OPEN5)
            rig.ib[:] = 0
        p0 = env.cube_pos(i).copy(); moved = placed = False; dmg0 = rig.dmg.copy(); st0 = rig.steps; ck = 0
        TR = {k: [] for k in ('eef', 'cube', 'tgt0', 'tgt_end', 'meta', 'ib', 'hand', 'htgt')}; frames = []; ib0 = float(np.linalg.norm(rig.ib))
        for ck in range(A.max_chunk):
            chunk = get_action(rig.obs(instr, seed * 10000 + pn * 100 + ck))
            if A.trace:
                TR['eef'].append(rig.eef()); TR['cube'].append(env.cube_pos(i).copy()); TR['tgt0'].append(np.asarray(chunk[0][:3], float))
                TR['tgt_end'].append(np.asarray(chunk[min(A.exec_h, len(chunk)) - 1][:3], float)); TR['meta'].append(float(chunk[0][9])); TR['ib'].append(rig.ib.copy()); TR['hand'].append(rig.hand11()); TR['htgt'].append(np.asarray(chunk[0][10:15], float))
                frames.append((rig.o['agentview_image'].copy(), rig.o['robot0_eye_in_hand_image'].copy()))
            for t in range(min(A.exec_h, len(chunk))): rig.exec15(chunk[t])
            if np.linalg.norm(env.cube_pos(i) - p0) > 0.03: moved = True
            if env._placed_ok(i) and (not A.strict or not touching(rig, i)): placed = True; break
        r = dict(seed=seed, piece=pn, shape=int(s), rank=int(rank), moved=bool(moved), placed=bool(placed), chunks=ck + 1,
                 steps=rig.steps - st0, dmg=(rig.dmg - dmg0).astype(int).tolist(), safe=bool(placed and (rig.dmg - dmg0).sum() == 0))
        if A.trace:
            r['ib0'] = round(ib0, 4); r['cube_end'] = np.round(env.cube_pos(i), 4).tolist(); r['slot'] = np.round(env.slot_pos(i)[:3], 4).tolist()
            np.savez_compressed(os.path.join(A.out, 'trace', f'{seed}_{pn}.npz'), slot=env.slot_pos(i)[:3], **{k: np.asarray(v) for k, v in TR.items()})
            if not placed: save_sheet(os.path.join(A.out, 'trace', f'fail_{seed}_{pn}.png'), frames)
        res.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
        if log: log.write(json.dumps(r) + '\n'); log.flush()
        if not placed:                                  # move the failed piece out (same as the recording protocol)
            env.sim.data.set_joint_qpos(env.cubes[i].joints[0], np.concatenate([[0.42, 0.55, env.table_offset[2] + 0.03 + 0.05 * pn], [1.0, 0, 0, 0]]))
            for _ in range(8): env.sim.step()
            env.sim.forward()
        if pn < 2: rig.home_and_advance()
    env.close(); return res

if A.replay:
    lab, D = labels_of(A.replay); seed = int(os.path.basename(A.replay)[2:8]); pn = int(os.path.basename(A.replay).split('_')[1][0])
    rig = Rig(seed); env = rig.env
    if pn > 0: print('replay supports only piece 0 (later pieces depend on the preceding ones)'); sys.exit()
    i = env.pickup_idx; p0 = env.cube_pos(i).copy()
    if os.environ.get('GR1_RT') == '1':                 # GR1 layout round trip: labels -> 26 dims -> back, verifies the mapping is invertible
        rt = np.stack([np.concatenate([G1.action_vec(a[:9], a[9:])[7:16], G1.action_vec(a[:9], a[9:])[20:26][G1.A_FROM]]) for a in lab])
        print('GR1 round-trip max error', float(np.abs(rt - lab).max()))
    for t, a in enumerate(lab): rig.exec15(a)
    for _ in range(60): rig.exec15(lab[-1])
    print(f'replay {os.path.basename(A.replay)}: piece displacement {np.linalg.norm(env.cube_pos(i)-p0)*100:.1f}cm placed={env._placed_ok(i)} '
          f'landing offset {np.round((env.cube_pos(i)[:2]-env.slot_pos(i)[:2])*1000).astype(int)}mm damage frames {rig.dmg.astype(int)} segment length {len(lab)}')
    sys.exit()

os.makedirs(A.out, exist_ok=True); log = open(os.path.join(A.out, 'results.jsonl'), 'a')
allr = []
for sd in range(A.seeds[0], A.seeds[0] + A.seeds[1]): allr += run_seed(sd, log)
n = len(allr); f = lambda k: sum(r[k] for r in allr)
print('=' * 60); print(f'[{A.head}] pieces {n}  moved {f("moved")}/{n}  placed {f("placed")}/{n} ({f("placed")/max(n,1)*100:.0f}%)  safe placed {f("safe")}/{n}')
for rk, nm in ((0, 'near'), (1, 'middle'), (2, 'far')):
    rr = [r for r in allr if r['rank'] == rk]; print(f'  {nm} row: placed {sum(r["placed"] for r in rr)}/{len(rr)}')
for sh in (0, 1, 2):
    rr = [r for r in allr if r['shape'] == sh]; print(f'  {SHAPE_WORD[sh]}: placed {sum(r["placed"] for r in rr)}/{len(rr)}')
