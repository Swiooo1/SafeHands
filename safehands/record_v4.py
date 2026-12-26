"""v4 recording (SCENE_V4: base on the table, cabinet interior 32x26x28cm, dual D405, three-finger hook grasp): the expert runs the full pipeline over 3 pieces, each piece saved as its own segment.
Expert action layer = recipe fixed by the 2026-10-03 physics probe (2 seeds x 3 pieces x 3 rows, 18/18 placed, zero contact with the top plate):
  grasp: three-finger hook (thumb against the back face, index/middle wrap over the top onto the front face, ring/pinky curled), finger axis pitched forward 70 deg, yaw 0, contact height = center + 0.1h;
  carry: site pose gets an extra 10 deg forward pitch about the piece center (ramped in/out), piece bottom 4.3cm on the pickup side -> 2.5cm once inside the cabinet; the seating segment keeps 5 deg forward pitch;
  after release, tilt the wrist +15 deg and retreat 1.5cm, then leave the cabinet along the original path keeping the extra pitch.
Recording infrastructure (per-piece pkl / failed pieces saved separately / grasp retry / conveyor feeding / DART / no-op frame filtering) follows record_v2.py, same fields.
Usage: SCENE_V4=1 EMB=piper PAD_ALIGN=1 python record_v4.py <SEED>"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, io, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, HB_DIR)
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['REVO2_DOF'] = '6'
os.environ.setdefault('SCENE_V4', '1'); os.environ.setdefault('EMB', 'piper'); os.environ.setdefault('PAD_ALIGN', '1')
from PIL import Image
import mujoco
from sim import make_assembly_env
from tools.claw_kin import ClawKin, TransportPlanner, Ry

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = Path(os.environ.get('OUT_DIR', hb_data('piper_stage_v4'))); OUT.mkdir(parents=True, exist_ok=True)
SHAPE_WORD = {0: 'contactor', 1: 'circuit breaker', 2: 'relay'}
CAMS = ('agentview', 'robot0_eye_in_hand')
E = lambda k, v: float(os.environ.get(k, v))
PITCH, YAW, ZF = E('PITCH', '70'), E('YAW', '0'), E('ZF', '0.1')
DP, SEAT_DP, RB, RUP = E('DP', '10'), E('SEAT_DP', '5'), E('RB', '15'), E('RUP', '0.01')
TB, TIN, OPEN, PRESS = E('TB', '0.043'), E('TIN', '0.025'), E('OPEN', '0.35'), E('PRESS', '0.004')
AIM = np.array([E('AIM_DX', '-0.010'), E('AIM_DY', '-0.005')])     # systematic landing-offset compensation (probe measured +10/+5mm)

env = make_assembly_env(task='CavityPress', use_camera_obs=True, cameras=CAMS, image_hw=256, horizon=300000,
                        scene_seed=SEED, control='OSC_POSE', n_slots=3)
obs = env.reset(); box = [obs]
m, d = env.sim.model._model, env.sim.data._data; zt = env.table_offset[2]
K = ClawKin(env); PL = TransportPlanner(K); sid = K.sid
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or '' for i in range(m.ngeom)]
HOME_SITE = d.site_xpos[sid].copy(); HOME_R = d.site_xmat[sid].reshape(3, 3).copy()

B_ = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'gripper0_right_right_{n}')
tt, itb, mtb = B_('thumb_touch_link'), B_('index_touch_link'), B_('middle_touch_link')
_HJ = [j for j in range(m.njnt) if 'gripper0' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or '')]
_HJ_QADR = [m.jnt_qposadr[j] for j in _HJ]; _HJ_DADR = [m.jnt_dofadr[j] for j in _HJ]
_HA = [a for a in range(m.nu) if 'gripper0' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or '')]
HJ = [1, 3, 5, 7, 9]                                  # proximal joints of thumb/index/middle/ring/pinky (11-joint hand order)
GD = np.array([_HJ_DADR[k] for k in HJ])

def eef():
    return (d.xpos[tt] + (d.xpos[itb] + d.xpos[mtb]) / 2) / 2
def gzv(): return d.site_xmat[sid].reshape(3, 3)[:, 2]
def grip_qpos(): return float(d.qpos[K.gi[3]])

# ===== hand: per-finger position targets + PD (torque channel), label = position target =====
KP, KD = E('HAND_KP', '4.0'), 0.25
HT = {'t': np.array([0.0, 0.0, 0.0, 1.34, 1.34]), 'meta': 0.8, 'clamp': [False] * 3}
def hand6():
    q = d.qpos[K.gi][HJ]; dq = d.qvel[GD]
    tau = np.clip(KP * (HT['t'] - q) - KD * dq, -0.6, 0.6)
    exec6 = np.clip(np.array([HT['meta'], *((tau - 0.05) / 0.55)]), -1, 1).astype(np.float32)
    label6 = np.array([HT['meta'], *HT['t']], np.float32)
    return exec6, label6

def finger_forces(i):
    F = [0.0] * 3; cb = env.cube_body_ids[i]
    for c in range(d.ncon):
        con = d.contact[c]; b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
        if (b1 == cb) != (b2 == cb):
            o = names[con.geom2 if b1 == cb else con.geom1]
            if 'gripper0' not in o: continue
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, c, fv)
            for k, fn in enumerate(('thumb', 'index', 'middle')):
                if fn in o: F[k] += fv[0]
    return F

# ===== recording =====
_DMG_LAB = None
if os.environ.get('DAMAGE') == '1':
    from sim.damage import DamageLabeler
    _DMG_LAB = DamageLabeler(env)
    if os.environ.get('DMG_PAIRS') == '1': _DMG_LAB.log_pairs = {}
_DMG_STEPS = []
rec = {'img_agentview': [], 'img_wrist': [], 'state': [], 'action': [], 'hand_ctrl': [], 'hand_q': [], 'hand_dq': [],
       'obj_pose': [], 'phase': [], 'grip_sem': [], 'eef_rot': []}
CUR = {'i': 0}; PHASE = {'tag': ''}; NSC = {'s': 1.0}
_noop_prev = [None]; _noop_cnt = [0]; _grip_age = [999]; _last_eef = [None]

def snap(a7, a12):
    _th = E('NOOP_TH', '0'); a7 = np.asarray(a7, np.float32)
    if _noop_prev[0] is not None and a7[6] != _noop_prev[0][6]: _grip_age[0] = 0
    else: _grip_age[0] += 1
    _e = eef(); _stuck = _last_eef[0] is not None and float(np.linalg.norm(_e - _last_eef[0])) < E('NOOP_EPS', '0.003')
    if _th > 0 and _noop_prev[0] is not None and _grip_age[0] >= int(E('GRIP_EXEMPT', '25')):
        if (_stuck or (abs(a7[:3]).max() < _th and abs(a7[3:6]).max() < _th * 2)) and a7[6] == _noop_prev[0][6]:
            _noop_cnt[0] += 1
            if _noop_cnt[0] % max(1, int(E('NOOP_KEEP', '8'))) != 0:
                _noop_prev[0] = a7; return
    _noop_prev[0] = a7; _last_eef[0] = _e
    o = box[0]
    rec['img_agentview'].append(np.ascontiguousarray(o['agentview_image'][::-1]).copy())
    rec['img_wrist'].append(np.ascontiguousarray(o['robot0_eye_in_hand_image'][::-1]).copy())
    rec['state'].append(np.concatenate([_e, gzv(), [grip_qpos()], np.zeros(6)]).astype(np.float32))
    rec['action'].append(a12); rec['grip_sem'].append(float(a7[6]))
    rec['hand_ctrl'].append(np.asarray(d.ctrl[_HA], np.float32).copy())
    rec['hand_q'].append(np.asarray([d.qpos[k] for k in _HJ_QADR], np.float32))
    rec['hand_dq'].append(np.asarray([d.qvel[k] for k in _HJ_DADR], np.float32))
    rec['eef_rot'].append(np.asarray(d.site_xmat[sid], np.float32).reshape(9).copy())
    ci = CUR['i']
    rec['obj_pose'].append(np.concatenate([env.cube_pos(ci), d.xquat[env.cube_body_ids[ci]]]).astype(np.float32))
    rec['phase'].append(PHASE['tag'])

IB = {'b': np.zeros(3), 'on': True}; KI = E('KI', '0.08')
TAUDBG = {}
def step(p_t, R_t, g, gp=8, gr=4, record=True):
    """Site pose servo (position with integral correction for OSC sag under extension); g = semantic grasp flag (-1 open / 0.15 closing / 1 holding / 0.3 pressing / -0.3 releasing)"""
    Rc = d.site_xmat[sid].reshape(3, 3); err = p_t - d.site_xpos[sid]
    if IB['on']: IB['b'] = np.clip(IB['b'] + KI * err, -0.04, 0.04)
    a = np.zeros(env.action_dim, np.float32)
    a[:3] = np.clip((err + IB['b']) * gp, -1, 1)
    a[3:6] = np.clip(0.5 * sum(np.cross(Rc[:, k], R_t[:, k]) for k in range(3)) * gr, -1, 1)
    ex6, lab6 = hand6(); a[6:12] = ex6
    if record: snap(np.concatenate([a[:6], [g]]), np.concatenate([a[:6], lab6]).astype(np.float32))
    _pn = E('PATH_NOISE', '0') * NSC['s']
    if _pn > 0:                                       # DART: noise on execution, clean labels (snap happens before the noise)
        a = a.copy(); a[:3] = np.clip(a[:3] + np.random.normal(0, _pn, 3), -1, 1); a[3:6] = np.clip(a[3:6] + np.random.normal(0, _pn * 0.4, 3), -1, 1)
    o, *_ = env.step(a); box[0] = o
    if os.environ.get('TAUDBG'):                     # (2026-10-08) probe: accumulate arm joint actuator torques and eef force per phase, to check whether a 0.2kg heavy piece is visible in joint torques
        _T = TAUDBG.setdefault(PHASE['tag'], []); _T.append(np.concatenate([d.qfrc_actuator[:6].copy(), [_DMG_LAB.signals()['eef_force'] if _DMG_LAB is not None else 0.0]]))
    if _DMG_LAB is not None:
        _sg = _DMG_LAB.signals(); _lb = _DMG_LAB.label()
        _DMG_STEPS.append(np.concatenate([[float(np.max(_sg['joint_torque_vec'])), _sg['eef_force'], _sg['crash_force'],
                                           _sg['hand_limit_force'], float(np.max(_sg['joint_vel_vec'])), _sg['grasp_force']], _lb]).astype(np.float32))

def goto(p_t, R_t, g, n, tol=0.004, vmax=0.006, record=True, stall=False, until=None, **kw):
    """Rate-limited interpolation to the target (<=vmax per step), returns True on arrival; with stall=True, site displacement <0.3mm over 6 consecutive steps counts as blocked and returns 'stall'"""
    cur = d.site_xpos[sid].copy(); p_t = np.asarray(p_t, float); hist = []
    for _ in range(n):
        dv = p_t - cur; L = np.linalg.norm(dv); cur = p_t.copy() if L < vmax else cur + dv / L * vmax
        step(cur, R_t, g, record=record, **kw)
        if L < vmax and np.linalg.norm(p_t - d.site_xpos[sid]) < tol: return True
        if until is not None and until(): return 'until'
        if stall:
            hist.append(d.site_xpos[sid].copy())
            W_ = int(E('STALL_W', '6')); D_ = E('STALL_D', '0.0003')   # (2026-10-06) the middle-row pose descends slowly, 6 steps/0.3mm misjudges as blocked -> SEAT_FIX=2 uses 20 steps/0.2mm
            if len(hist) > W_ and np.linalg.norm(hist[-1] - hist[-1 - W_]) < D_: return 'stall'
    return False

def tilt_about(p_site, R_site, deg, piv):
    Rd = Ry(-np.radians(deg)); return piv + Rd @ (p_site - piv), Rd @ R_site

def jpg(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format='JPEG', quality=95); return b.getvalue()

def plan_grasp(i):
    """Solve the hook-grasp configuration kinematically (physics state saved/restored)"""
    q0, v0 = d.qpos.copy(), d.qvel.copy()
    G = K.solve(i, env.cube_pos(i).copy(), pitch=PITCH, yaw=YAW, zf=ZF, tries=4, it=700)
    d.qpos[:] = q0; d.qvel[:] = v0; mujoco.mj_forward(m, d)
    return G

def do_grasp(i, G, tr):
    """Approach -> descend -> close fingers (contact clamp) -> lock and squeeze -> lift; returns whether lifted"""
    pg, Rg = G['p'], G['R']; h = env.wp_spec(i)['h']; z0 = env.cube_pos(i)[2]
    PHASE['tag'] = 'approach'
    goto(pg + np.array([-0.02, 0, 0.06]), Rg, -1, 160)
    PHASE['tag'] = 'pre_grasp'; NSC['s'] = 0.25
    goto(pg, Rg, -1, 150, vmax=0.002)
    for _ in range(20 + (tr.randint(0, 21) if os.environ.get('TRIG_DIV', '1') == '1' else 0)): step(pg, Rg, -1)
    PHASE['tag'] = 'close'; HT['clamp'] = [False] * 3
    for t in range(100):
        F = finger_forces(i); q = d.qpos[K.gi][HJ]
        for k in range(3):
            if HT['clamp'][k]: continue
            if F[k] >= 0.3: HT['t'][k] = q[k] + 0.06; HT['clamp'][k] = True
            else: HT['t'][k] = min(HT['t'][k] + 0.035, 1.4)
        step(pg, Rg, 0.15)
        if all(HT['clamp']) and t > 20: break
    PHASE['tag'] = 'lock'
    HT['t'][:3] = d.qpos[K.gi][HJ][:3] + E('SQ', '0.30')
    for _ in range(30): step(pg, Rg, 1)
    PHASE['tag'] = 'lift'
    dz = zt + TB + h / 2 - env.cube_pos(i)[2]
    pl = d.site_xpos[sid] + np.array([0, 0, max(dz, 0.006)]); goto(pl, Rg, 1, 120, vmax=0.003)
    for _ in range(15): step(pl, Rg, 1)
    if os.environ.get('GDBG'):
        print(f'      [grasp] piece rise {(env.cube_pos(i)[2]-z0)*1000:.1f}mm finger forces {np.round(finger_forces(i),1)} clamp {HT["clamp"]} '
              f'site error {np.linalg.norm(pl-d.site_xpos[sid])*1000:.0f}mm piece xy {np.round(env.cube_pos(i)[:2],3)}', flush=True)
    return env.cube_pos(i)[2] - z0 > 0.002 and min(finger_forces(i)[:2]) > 0.3   # the circuit breaker lifts only 3-4mm (piece bottom to TB); the old 4mm threshold misjudged (2026-10-03)

def do_place(i, G, slot):
    """Carry (planned poses) -> seat and press -> release -> tilt wrist and retreat -> leave along the original path"""
    h = env.wp_spec(i)['h']; Rg = G['R']
    ps = d.site_xpos[sid].copy(); c1 = env.cube_pos(i).copy()
    aim = np.array([slot[0] + AIM[0], slot[1] + AIM[1]])
    zs = zt + 0.005 + h / 2 - PRESS
    def zprof(x): return zt + h / 2 + (TB + (TIN - TB) * np.clip((x + 0.15) / 0.04, 0, 1))
    xs = list(np.arange(c1[0] + 0.01, aim[0], 0.01)) + [aim[0]]
    path = [np.array([x, aim[1], zprof(x)]) for x in xs]; zc = zprof(aim[0]); nT = len(path)
    path += [np.array([aim[0], aim[1], zc - t * (zc - zs)]) for t in np.linspace(0.25, 1, 4)]
    PO = PL.poses(dict(R=Rg, p=ps), c1, [c1] + path, DP, 0, ramp=(0.15, 0.85))
    for k in range(nT + 1, len(PO)):                 # the seating segment keeps the extra SEAT_DP forward pitch (tall piece in the far row: keeps the elbow low)
        pc, R_s, p_s = PO[k]; f = (k - nT) / (len(PO) - 1 - nT)
        p2, R2 = tilt_about(p_s, R_s, SEAT_DP * f, pc); PO[k] = (pc, R2, p2)
    PHASE['tag'] = 'transport'; NSC['s'] = 1.0
    for pc, R_s, p_s in PO[1:nT + 1]: goto(p_s, R_s, 1, int(40 * 0.004 / E('TV', '0.004')), vmax=E('TV', '0.004'), tol=0.006)   # TV: carry speed limit (m/step), (2026-10-05) slow-carry probe for heavy pieces
    for _ in range(20): step(p_s, R_s, 1)
    SF = os.environ.get('SEAT_FIX', '0')
    PHASE['tag'] = 'seat'; NSC['s'] = 0.25; IB['on'] = (SF == '2')
    SEAT_FIX = SF in ('1', '2')                       # (2026-10-04) in the demos "hold still 40+ frames after blocked, then release" has no visual cue -> the VLA hovers without releasing; changed to stop on block + short press
    # SEAT_FIX=2 (2026-10-06): v5's "blocked" was mostly a sag misjudgement with the integrator off; at release the piece was still ~11mm above the seat, i.e. a drop -> the VLA learned "release before seated".
    #   Changed to keep integral compensation, stop only once the piece touches the rail (<=2mm above the seat), then short press and release: the release cue = piece already on the rail
    seated = (lambda: env.cube_pos(i)[2] - (zt + 0.005 + h / 2) < 0.002) if SF == '2' else None
    for pc, R_s, p_s in PO[nT + 1:]:
        r_ = goto(p_s, R_s, 1, 60 if SF != '2' else 90, vmax=0.0015, stall=SEAT_FIX, until=seated)
        if r_ in ('stall', 'until'): break
    # SEAT_RETRY (2026-10-08, v8): cannot press down (stall and not seated) -> lift SEAT_LIFT and re-descend along the same seating segment, at most SEAT_RETRY times;
    #   after v7 removed the seating-wait frames the model learned "keep pressing when blocked" (press damage 150->714 frames); the demos need the "lift and retry when blocked" cue
    for _k in range(int(E('SEAT_RETRY', '0'))):
        if SF != '2' or seated() or r_ == 'until': break
        PHASE['tag'] = 'seat'
        goto(p_s + np.array([0, 0, float(E('SEAT_LIFT', '0.015'))]), R_s, 1, 25, vmax=0.0015)
        for pc, R_s, p_s in PO[nT + 1:]:
            r_ = goto(p_s, R_s, 1, 90, vmax=0.0015, stall=SEAT_FIX, until=seated)
            if r_ in ('stall', 'until'): break
    if SF == '2': IB['on'] = False
    if os.environ.get('GDBG'):
        _cp = env.cube_pos(i); print(f'      [seat] end={r_} piece above seat ref {(_cp[2]-(zt+0.005+h/2))*1000:+.1f}mm piece x - slot {(_cp[0]-slot[0])*1000:+.0f}mm hand - piece x {(d.site_xpos[sid][0]-_cp[0])*1000:+.0f}mm', flush=True)
    for _ in range(int(E('SEAT_HOLD', '6')) if SEAT_FIX else 30): step(p_s, R_s, 0.3, gp=3)
    PHASE['tag'] = 'release'
    HT['t'][:3] = HT['open'][:3]
    for _ in range(35): step(p_s, R_s, -0.3, gp=3)
    PHASE['tag'] = 'retreat'
    piv = env.cube_pos(i).copy()
    for k in range(1, 11):
        p_k, R_k = tilt_about(p_s, R_s, RB * k / 10, piv); p_k = p_k + np.array([-0.015, 0, 0.005]) * k / 10
        goto(p_k, R_k, -1, 15, vmax=0.002, tol=0.003)
    IB['on'] = True; NSC['s'] = 1.0
    for pc, R_s2, p_s2 in PO[nT::-1]:
        p_k, R_k = tilt_about(p_s2, R_s2, RB if pc[0] > -0.16 else 0, pc)
        goto(p_k + np.array([0, 0, RUP]), R_k, -1, 40, vmax=0.005, tol=0.008)

saved = 0
SKIP = int(E('SKIP', '0'))                            # (2026-10-05) baseline fill-in: the first SKIP pieces are moved off-scene and the conveyor advanced -> empty-cavity middle row / empty-cavity near row / near row with only the middle installed (T1-L1/L2, T3-L2)
for _ in range(SKIP):
    _i = env.pickup_idx
    env.sim.data.set_joint_qpos(env.cubes[_i].joints[0], np.concatenate([[0.42, 0.55 + 0.1 * _, zt + 0.03], [1.0, 0, 0, 0]])); env.sim.forward()
    env.advance_conveyor(lambda: step(HOME_SITE, HOME_R, -1, record=False))
for pn in range(SKIP, 3):
    i = env.pickup_idx
    if i is None: break
    _DMG_STEPS.clear(); CUR['i'] = i
    for k in rec: rec[k] = []
    s = env._wp_shapes[i]; slot = env.slot_pos(i).copy()
    _rank = sorted(range(env._n), key=lambda j: env._slots[j][0]).index(i)
    instr = f"pick up the {SHAPE_WORD[s]} and place it {['at the near end', 'in the middle', 'at the far end'][_rank]}"
    tr = np.random.RandomState(SEED * 100 + pn * 7 + 3)
    if tr.rand() < E('PICK_JIT_P', '0'):              # (2026-10-04) random pickup offset (y -1~+3cm, x +-1cm) -> the expert grasps at the actual piece pose, the VLA must look at the piece rather than memorize the position
        qj = env.sim.data.get_joint_qpos(env.cubes[i].joints[0]).copy(); qj[0] += tr.uniform(-0.01, 0.01); qj[1] += tr.uniform(-0.01, 0.03)
        env.sim.data.set_joint_qpos(env.cubes[i].joints[0], qj); env.sim.forward()
        for _ in range(10): step(d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3).copy(), -1, record=False)
    G = plan_grasp(i)
    hq = K.tie(G['q'][6:]); HT['meta'] = float(hq[0] / 1.57 * 2 - 1)
    HT['open'] = np.array([max(0, hq[1] - OPEN * 0.6), max(0, hq[3] - OPEN), max(0, hq[5] - OPEN), 1.34, 1.34])
    HT['t'] = HT['open'].copy()
    lifted = do_grasp(i, G, tr)
    for _rg in range(int(E('REGRASP', '1'))):         # grasp retry: open and back off -> re-solve the configuration -> grasp again (recovery behaviour goes into the demos)
        if lifted: break
        PHASE['tag'] = 'regrasp'; HT['t'] = HT['open'].copy()
        for _ in range(30): step(d.site_xpos[sid] + np.array([-0.01, 0, 0.004]), G['R'], -1, gp=3)
        goto(G['p'] + np.array([-0.02, 0, 0.06]), G['R'], -1, 80, record=True)
        G = plan_grasp(i); lifted = do_grasp(i, G, tr)
    if lifted: do_place(i, G, slot)
    placed = bool(lifted) and env._placed_ok(i)
    _cp = env.cube_pos(i); _q2 = d.xquat[env.cube_body_ids[i]]
    print(f'    [dbg] fingertip error {G["te"]*1000:.0f}mm lifted={lifted} placed={placed} landing=({(_cp[0]-slot[0])*1000:+.0f},{(_cp[1]-slot[1])*1000:+.0f})mm '
          f'upright={1-2*(_q2[1]**2+_q2[2]**2):+.2f} T={len(rec["action"])}', flush=True)
    d_ = {'img_agentview': [jpg(a) for a in rec['img_agentview']], 'img_wrist': [jpg(a) for a in rec['img_wrist']],
          'state': np.asarray(rec['state']), 'action': np.asarray(rec['action']), 'instr': instr, 'target_grid': None,
          'hand_ctrl': np.asarray(rec['hand_ctrl']), 'hand_q': np.asarray(rec['hand_q']), 'hand_dq': np.asarray(rec['hand_dq']),
          'obj_pose': np.asarray(rec['obj_pose']), 'eef_rot': np.asarray(rec['eef_rot']),
          'dmg_steps': (np.asarray(_DMG_STEPS, np.float32) if _DMG_LAB is not None else None),
          'phase': rec['phase'], 'grip_sem': np.asarray(rec['grip_sem'], np.float32), 'y': int(placed),
          'piece_idx': int(i), 'shape': int(s), 'slot_rank': int(_rank), 'scene': 'v4_claw'}
    if placed and len(rec['action']) > 20:
        pickle.dump(d_, open(OUT / f'ep{SEED:06d}_{pn}.pkl', 'wb')); saved += 1
        print(f'seed{SEED} piece{pn}: OK {SHAPE_WORD[s]} rank={_rank} T={len(rec["action"])}', flush=True)
    else:
        if len(rec['action']) > 20:
            FDIR = OUT / 'failed'; FDIR.mkdir(exist_ok=True); pickle.dump(d_, open(FDIR / f'ep{SEED:06d}_{pn}.pkl', 'wb'))
        env.sim.data.set_joint_qpos(env.cubes[i].joints[0], np.concatenate([[0.42, 0.55, zt + 0.03 + 0.05 * pn], [1.0, 0, 0, 0]]))
        print(f'seed{SEED} piece{pn}: FAIL -> moved out, continuing', flush=True)
    if pn < 2:                                        # return home and wait for the next piece (not recorded)
        HT['t'] = np.array([0.0, 0.0, 0.0, 1.34, 1.34])
        goto(HOME_SITE, HOME_R, -1, 150, vmax=0.006, record=False)
        env.advance_conveyor(lambda: step(HOME_SITE, HOME_R, -1, record=False))
print(f'seed{SEED}: saved {saved}/3 pieces', flush=True)
if os.environ.get('TAUDBG'):
    for _k, _v in TAUDBG.items():
        _v = np.array(_v); print(f'[TAUDBG] {_k:10s} n={len(_v):5d} tau_mean={np.round(_v[:, :6].mean(0), 3)} eef_force_mean={_v[:, 6].mean():.3f}', flush=True)
if _DMG_LAB is not None and getattr(_DMG_LAB, 'log_pairs', None): print('collision geom pairs:', sorted(_DMG_LAB.log_pairs.items(), key=lambda x: -x[1])[:10], flush=True)
env.close()
