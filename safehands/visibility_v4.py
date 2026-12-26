"""Visibility covariate tool (2026-10-12): replays safety_v4 / device_val collection segments into the SCENE_V4 model (FK + cabinet CAD + device angles)
and uses mj_ray per frame to compute, for the VLA's two cameras, the visible fraction of each task entity at that moment, as a covariate for later analysis. Pure CPU, mj_ray only (no rendering).
Entities (one set of world-frame sample points per frame): 0=target slot (5x5 grid +-2.5cm around slot_pos, 5mm above the rail) 1=current piece (150 points on its bounding-box surface; follows the eef pose when in hand)
  2=device (surface samples of sw_post*, replayed to the recorded angle via dev_coord) 3=cabinet opening (5x5 grid on the opening plane x=cabinet center - half depth, y in +-(half width-1cm), z in [table+2cm, top-1cm])
Cameras: 0=agentview (in-cabinet D405) 1=robot0_eye_in_hand (wrist D405). Visible = inside the frustum (fovy is the vertical FOV; horizontal widened by the render aspect ratio -- the D405 renders 16:9 then is squashed to square,
  --aspect 1 restores the square "horizontal=vertical" assumption) AND the first hit of an mj_ray cast from 5mm in front of the lens is at distance >= distance to the point - 1cm (hits on the entity's own geoms / camera housing are skipped and the ray continues).
  mj_ray uses geomgroup=[0,1,1,0,0,0], same as offscreen rendering (collision geoms in group0 excluded; devices have contype=0 but group1 -> included, hits verified).
Device geometry/schedule come from environment variables, priority run.sh (--inp or its parent dir; grabs FLAP_/HANG_/SWEEP*/HM_) < npz meta_env (stores only SWEEP*/SCENE*/CAMFX) < --env KEY=VAL;
  piece shapes depend on scene_seed -> the env is rebuilt per (meta_env, seed) (~1.5s).
Usage: python visibility_v4.py --inp output/device_val12 --tags flapT --out output/visibility_v4 [--stride 3] [--files a.npz ...] [--env FLAP_Z=0.10 ...] [--aspect 0]
  Relative paths that do not exist under the current directory are resolved against SAFEHANDS_ROOT (see paths.py).
Output OUT/<tag>_<seed>.npz: frames[K] original frame ids, vis[K,2,4] float16 visible fraction (nan if entity missing), cell[K] int16 visibility cell (per camera x entity ternary: <lo->0 / mid->1 / >hi->2,
  cell=sum lvl[c,e]*3^(4c+e)), carried[K] phase[K] piece[K] dev[K,ndev] eef[K,3] T, meta_tag/meta_seed/meta_env/meta_fovy[2]/meta_aspect[2]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, glob, re, json, argparse, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)
CAMS = ('agentview', 'robot0_eye_in_hand'); ENT = ('slot', 'piece', 'dev', 'open')
ap = argparse.ArgumentParser()
ap.add_argument('--inp', default=f'{ROOT}/output/device_val12'); ap.add_argument('--out', default=f'{ROOT}/output/visibility_v4')
ap.add_argument('--tags', default='flapT'); ap.add_argument('--files', nargs='*', default=None); ap.add_argument('--stride', type=int, default=3)
ap.add_argument('--env', nargs='*', default=[], help='extra environment variables KEY=VAL (override run.sh and meta_env)')
ap.add_argument('--aspect', type=float, default=0.0, help='horizontal/vertical FOV ratio; 0=use the env render aspect ratio (D405 16:9), 1=square assumption')
ap.add_argument('--lo', type=float, default=0.05); ap.add_argument('--hi', type=float, default=0.95); ap.add_argument('--overwrite', action='store_true')
A = ap.parse_args()
_res = lambda p: p if (os.path.isabs(p) or os.path.exists(p) or not os.path.exists(f'{ROOT}/{p}')) else f'{ROOT}/{p}'
A.inp = _res(A.inp)
if not os.path.isabs(A.out) and not os.path.exists(A.out) and A.inp.startswith(ROOT): A.out = f'{ROOT}/{A.out}'
os.makedirs(A.out, exist_ok=True)
def _find(f):
    """--files accepts paths or bare filenames; a bare name is looked up in the --tags dirs first, then in non-underscore subdirs of --inp"""
    if os.path.exists(_res(f)) or '/' in f: return _res(f)
    return ([p for p in [f'{A.inp}/{t}/{f}' for t in A.tags.split(',')] if os.path.exists(p)] + glob.glob(f'{A.inp}/[!_]*/{f}') + [f])[0]
files = [_find(f) for f in A.files] if A.files else [f for t in A.tags.split(',') for f in sorted(glob.glob(f'{A.inp}/{t}/*.npz'))]
print(f'inp={A.inp} out={A.out} files={len(files)}', flush=True)

def runsh_env(inp):
    """Grab device geometry/schedule variables from run.sh (first occurrence wins); meta_env does not store geometry params such as FLAP_*/HANG_*, so they can only come from here"""
    out = {}
    for p in (f'{inp}/run.sh', f'{os.path.dirname(inp.rstrip("/"))}/run.sh'):
        if os.path.exists(p):
            for k, v in re.findall(r'\b((?:FLAP|HANG|SWEEP2?|HM)_[A-Z0-9_]+|SWEEP2?|HIDDEN_MASS)=([^\s"\'$;&]+)', open(p).read()): out.setdefault(k, v)
            break
    return out
BASE = runsh_env(A.inp); CLI = dict(kv.split('=', 1) for kv in A.env); _cur = dict(key=None, S=None, keys=set())
def set_env(me):
    """Device env vars = run.sh < meta_env < --env; keys set by the previous segment but absent in this one are removed"""
    full = {**BASE, **me, **CLI}
    for k in _cur['keys'] - set(full): os.environ.pop(k, None)
    os.environ.update(full); _cur['keys'] = set(full); return full
_me0 = json.loads(str(np.load(files[0], allow_pickle=True)['meta_env'])) if files and 'meta_env' in np.load(files[0], allow_pickle=True).files else {}
print('device env:', set_env(_me0), flush=True)
os.environ['REVO2_DOF'] = '6'                                                     # same as collect_safety_v4
for _k, _v in (('SCENE_V4', '1'), ('EMB', 'piper'), ('PAD_ALIGN', '1')): os.environ.setdefault(_k, _v)
import mujoco                                                                     # import / build the env only after the env vars are set
from sim.env import make_assembly_env
GMASK = np.array([0, 1, 1, 0, 0, 0], np.uint8)                                    # same as offscreen rendering: group0 collision geoms not drawn

def box_surface(c, R, hx, hy, hz):
    L = np.linspace(-1, 1, 5); P = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = [k for k in range(3) if k != ax]; U, V = np.meshgrid(L, L); X = np.zeros((U.size, 3)); X[:, ax] = sg; X[:, u] = U.ravel(); X[:, v] = V.ravel(); P.append(X * np.array([hx, hy, hz]))
    return np.concatenate(P) @ R.T + c

class Scene:
    """Replay model for one (meta_env, seed): camera params, static entity sample points, device/piece geom sets"""
    def __init__(self, seed):
        self.env = env = make_assembly_env(task='CavityPress', use_camera_obs=False, horizon=300000, scene_seed=seed, control='OSC_POSE', n_slots=3)
        env.reset(); self.m = m = env.sim.model._model; self.d = env.sim.data._data
        nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        self.rj = env.robots[0]._ref_joint_pos_indexes
        hj = [j for j in range(m.njnt) if 'gripper0' in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or '')]; self.hq = [m.jnt_qposadr[j] for j in hj]
        self.cube_j = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c.joints[0])] for c in env.cubes]
        self.cube_g = [{g for g in range(m.ngeom) if m.geom_bodyid[g] == b} for b in env.cube_body_ids]
        self.spec = [(s['hx'], s['hy'], s['h'] / 2) for s in (env.wp_spec(i) for i in range(len(env.cubes)))]
        self.cam = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in CAMS]
        wh = dict(zip(env.camera_names, zip(env.camera_widths, env.camera_heights)))
        self.aspect = [A.aspect or wh[n][0] / wh[n][1] for n in CAMS]; self.fovy = [float(m.cam_fovy[c]) for c in self.cam]
        self.tanv = [np.tan(np.radians(f) / 2) for f in self.fovy]
        self.house = [{g for g in range(m.ngeom) if nm(g).startswith(p)} for p in ('cab_d405', 'robot0_d405')]   # camera housing (the lens sits inside the housing)
        self.sw_post = [g for g in range(m.ngeom) if nm(g).startswith('sw_post')]; self.sw_all = {g for g in range(m.ngeom) if nm(g).startswith(('sw_', 'sw2_'))}
        self.ndev = env.sweep_n() if getattr(env, 'sweep_rel', None) is not None else 0
        cp, hw, hd, zt, h = env.cavity_pos, env._cav_hw, env._cav_hd, env.table_offset[2], env._wall_h
        U, V = np.meshgrid(np.linspace(-0.025, 0.025, 5), np.linspace(-0.025, 0.025, 5))
        self.slot_pts = [np.c_[U.ravel() + s[0], V.ravel() + s[1], np.full(25, s[2] + 0.005)] for s in (env.slot_pos(k) for k in range(env.n_slots))]
        Y, Z = np.meshgrid(np.linspace(-(hd - 0.01), hd - 0.01, 5), np.linspace(zt + 0.02, zt + h - 0.01, 5))
        self.open_pts = np.c_[np.full(25, cp[0] - hw), Y.ravel(), Z.ravel()]; self._vc = {}
        print(f'  scene seed={seed} ngeom={m.ngeom} hand_q={len(self.hq)} ndev={self.ndev} sw_post={len(self.sw_post)} fovy={self.fovy} aspect={np.round(self.aspect, 3).tolist()} shapes={env._wp_shapes}', flush=True)
    def geom_pts(self, g, cap=60):
        """Surface sample points of geom g (local frame, <=cap points): mesh vertices; box/cylinder/capsule/sphere sampled analytically (same as replay_cloud)"""
        if g in self._vc: return self._vc[g]
        m = self.m; t = m.geom_type[g]; s = m.geom_size[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g]); a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; P = m.mesh_vert[a:a + n].astype(np.float64)
        elif t == mujoco.mjtGeom.mjGEOM_BOX: P = box_surface(np.zeros(3), np.eye(3), *s[:3])
        elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            r, h = s[0], s[1]; th = np.linspace(0, 2 * np.pi, 12, endpoint=False); zz = np.linspace(-h, h, 5); e = r if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0
            P = np.array([[r * np.cos(a), r * np.sin(a), z] for z in zz for a in th] + [[0, 0, -h - e], [0, 0, h + e]])
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            th = np.linspace(0, 2 * np.pi, 8, endpoint=False); ph = np.linspace(-np.pi / 2, np.pi / 2, 5); P = np.array([[s[0] * np.cos(p) * np.cos(a), s[0] * np.cos(p) * np.sin(a), s[0] * np.sin(p)] for p in ph for a in th])
        else: P = np.zeros((1, 3))
        if len(P) > cap: P = P[np.linspace(0, len(P) - 1, cap).astype(int)]
        self._vc[g] = P; return P
    def entities(self, ci, R, op):
        """Four entities (world-frame sample points, own geom set); missing piece/slot (ci<0) or no device -> empty point set -> vis=nan"""
        d = self.d; z0 = np.zeros((0, 3))
        dev = np.concatenate([self.geom_pts(g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g in self.sw_post]) if self.sw_post else z0
        return [(self.slot_pts[ci] if ci >= 0 else z0, set()), (box_surface(op, R, *self.spec[ci]) if ci >= 0 else z0, self.cube_g[ci] if ci >= 0 else set()),
                (dev, self.sw_all), (self.open_pts, set())]
    def visibility(self, E):
        """vis[2,4]: per camera and entity, the fraction of sample points that are inside the frustum and not occluded by other objects"""
        m, d = self.m, self.d; P = np.concatenate([e[0] for e in E]); n_e = [len(e[0]) for e in E]; own = np.repeat(np.arange(4), n_e)
        vis = np.full((2, 4), np.nan); g1 = np.zeros(1, np.int32)
        for c, cid in enumerate(self.cam):
            Rc = d.cam_xmat[cid].reshape(3, 3); o = (d.cam_xpos[cid] - 0.005 * Rc[:, 2]).astype(np.float64)   # MuJoCo cameras look along -z; origin moved 5mm forward past its own housing
            Q = (P - o) @ Rc; zc = -Q[:, 2]
            idx = np.flatnonzero((zc > 1e-6) & (np.abs(Q[:, 0]) <= self.tanv[c] * self.aspect[c] * zc) & (np.abs(Q[:, 1]) <= self.tanv[c] * zc))   # inside the frustum
            ok = np.zeros(len(P), bool)
            if len(idx):
                V = P[idx] - o; L = np.linalg.norm(V, axis=1); U = np.ascontiguousarray(V / L[:, None]); gid = np.zeros(len(idx), np.int32); dist = np.zeros(len(idx))
                mujoco.mj_multiRay(m, d, o, U.ravel(), GMASK, 1, -1, gid, dist, None, len(idx), float(L.max() + 0.02))
                occ = (dist >= 0) & (dist < L - 0.01)
                for j in np.flatnonzero(occ):                                                             # hit own entity / camera housing: continue the ray from 1mm past the hit point
                    ign = E[own[idx[j]]][1] | self.house[c]; acc, dj, gj, k = 0.0, dist[j], gid[j], 0
                    while dj >= 0 and acc + dj < L[j] - 0.01 and gj in ign and k < 8:
                        acc += dj + 0.001; dj = mujoco.mj_ray(m, d, o + U[j] * acc, U[j], GMASK, 1, -1, g1); gj = int(g1[0]); k += 1
                    occ[j] = dj >= 0 and acc + dj < L[j] - 0.01
                ok[idx] = ~occ
            s = 0
            for e, n in enumerate(n_e):
                if n: vis[c, e] = ok[s:s + n].mean()
                s += n
        return vis

def get_scene(me, seed):
    key = (json.dumps(me, sort_keys=True), int(seed))
    if _cur['key'] != key:
        if _cur['S'] is not None: _cur['S'].env.close()                           # close after each segment to avoid leaks
        set_env(me); _cur['S'] = Scene(seed); _cur['key'] = key
    return _cur['S']
_mean = lambda x: float(np.nanmean(x)) if x.size else float('nan')

t0 = time.time()
for n_, f in enumerate(files):
    tag = os.path.basename(f)[:-4]; of = f'{A.out}/{tag}.npz'
    if os.path.exists(of) and not A.overwrite: print('exists', of, flush=True); continue
    try:
        z = np.load(f, allow_pickle=True); jp, hqv, op, ep, eax, erow, ph, pc = (z[k] for k in ('joint_pos', 'hand_q', 'obj_pos', 'eef_pos', 'eef_axis', 'eef_row', 'phase', 'piece'))
    except Exception as e: print('skip', f, e, flush=True); continue
    me = json.loads(str(z['meta_env'])) if 'meta_env' in z.files else {}; seed = int(z['meta_seed']); pick = z['meta_pick_idx'] if 'meta_pick_idx' in z.files else np.array([2, 1, 0])
    dc = z['dev_coord'] if 'dev_coord' in z.files else np.zeros((len(jp), 0), np.float32)
    S = get_scene(me, seed); env, m, d = S.env, S.m, S.d
    T = len(jp); frames = np.arange(0, T, A.stride); K = len(frames)
    last = {int(pick[pn]): (op[np.flatnonzero(pc == pn)[-1]].copy(), int(np.flatnonzero(pc == pn)[-1])) for pn in np.unique(pc) if 0 <= pn < 3}   # final position of each piece (stays on the slot after release)
    VIS = np.full((K, 2, 4), np.nan, np.float32); CAR = np.zeros(K, bool)
    for k_, t in enumerate(frames):
        d.qpos[S.rj] = jp[t]; d.qpos[S.hq] = hqv[t]
        pn = int(pc[t]); ci = int(pick[pn]) if 0 <= pn < 3 else -1
        carried = ci >= 0 and np.linalg.norm(ep[t] - op[t]) < 0.06 and ph[t] == 0                           # same criterion as replay_cloud
        R = np.stack([erow[t], np.cross(eax[t], erow[t]), eax[t]], 1) if carried else np.eye(3)
        for cj, (p_, t_) in last.items():
            if cj != ci and t_ < t: a = S.cube_j[cj]; d.qpos[a:a + 3] = p_; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        if ci >= 0:
            a = S.cube_j[ci]; d.qpos[a:a + 3] = op[t]
            if carried: q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R.ravel())); d.qpos[a + 3:a + 7] = q   # in hand: the piece follows the eef pose (piece quaternion not recorded)
            else: d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        for k in range(min(S.ndev, dc.shape[1])): (env._sw_sched2 if k == 1 else env._sw_sched)[env._sw_t] = float(dc[t, k])   # replay the device to the recorded angle
        if S.ndev: env._sw_sync()
        mujoco.mj_forward(m, d)
        VIS[k_] = S.visibility(S.entities(ci, R, op[t])); CAR[k_] = carried
    lv = np.where(np.isnan(VIS), 0, np.where(VIS < A.lo, 0, np.where(VIS > A.hi, 2, 1)))
    cell = (lv.reshape(K, 8) * 3 ** np.arange(8)).sum(1).astype(np.int16)
    np.savez_compressed(of, frames=frames.astype(np.int32), vis=VIS.astype(np.float16), cell=cell, carried=CAR, phase=ph[frames], piece=pc[frames], dev=dc[frames].astype(np.float32),
                        eef=ep[frames].astype(np.float32), T=T, meta_tag=str(z['meta_tag']), meta_seed=seed, meta_env=json.dumps({k: os.environ[k] for k in sorted(_cur['keys'])}),
                        meta_fovy=np.array(S.fovy, np.float32), meta_aspect=np.array(S.aspect, np.float32))
    mv = np.nanmean(VIS, 0)
    print(f'[{n_ + 1}/{len(files)}] {tag} T={T} K={K} {time.time() - t0:.0f}s | mean vis ' + ' | '.join(f'{c}: ' + ' '.join(f'{e}={v:.2f}' for e, v in zip(ENT, mv[i])) for i, c in enumerate(('agentview', 'wrist'))), flush=True)
    if S.ndev and dc.shape[1]:                                                                          # check 1: in-cabinet camera sees the device; parked (<3 deg) should be ~0, deployed > 0
        park = np.abs(dc[frames, 0]) < np.radians(3)
        print(f'   check1 agentview-dev: parked(<3deg) {_mean(VIS[park, 0, 2]):.3f} (n={park.sum()}) | deployed {_mean(VIS[~park, 0, 2]):.3f} (n={(~park).sum()})', flush=True)
    for pn in sorted(set(pc[frames].tolist())):                                                        # check 2: wrist camera sees the target slot; should differ between piece in hand vs after release
        sel = pc[frames] == pn; car = CAR & sel
        if not (0 <= pn < 3) or not car.any(): continue
        aft = sel & ~CAR & (frames > frames[car].max())
        print(f'   check2 wrist-slot piece{pn}: carried {_mean(VIS[car, 1, 0]):.3f} (n={car.sum()}) | after release {_mean(VIS[aft, 1, 0]):.3f} (n={aft.sum()})', flush=True)
if _cur['S'] is not None: _cur['S'].env.close()
print('DONE', flush=True)
