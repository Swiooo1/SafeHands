"""C2 device perception (2026-10-15, spec-free): uses only the in-cabinet D405 depth + self-model masks of the robot/pieces to obtain a per-frame "moving device point cloud", without reading the device spec.
Pipeline (per episode): restore by block snapshot -> within each block write the recorded joint angles / fingers / current piece position / device coordinate frame by frame -> render in-cabinet camera depth and segmentation ->
  mask out robot and piece pixels (on the real robot the same mask comes from rendering URDF/CAD at the known joint angles) -> compare with the static background depth (one-off empty-cabinet scan, device parked, no robot),
  pixels that got closer by > BG_EPS are the moving device -> back-project to the world frame, voxel-downsample and store the cloud.
Also stores body keypoints (hand, forearm, carried piece) and ground-truth dev_dist / dev_hit, so perceive_check can verify "perceived distance <-> ground-truth hit".
Usage: MUJOCO_GL=egl python perceive_v4.py --npz <episode.npz> --out <output.npz> [--max-blocks N]
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import binary_dilation
ap = argparse.ArgumentParser(); ap.add_argument('--npz', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--H', type=int, default=90); ap.add_argument('--W', type=int, default=160); ap.add_argument('--max-blocks', type=int, default=0)
ap.add_argument('--npts', type=int, default=128, help='max points stored per frame (random subset after voxel downsampling)'); ap.add_argument('--voxel', type=float, default=0.01)
A = ap.parse_args()
BG_EPS = 0.01                                   # foreground only if closer than the background by more than 1 cm (D405 close-range depth noise level)
DIL = 2                                         # self-mask dilation in pixels (depth/segmentation misalignment at contours leaves a ring of false foreground; same for real-robot calibration error)
z = np.load(A.npz, allow_pickle=True)
for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v
from v4_rig import Cfg, Rig
import mujoco
rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0)); m, d, env = rig.m, rig.d, rig.env
O = mujoco.mjtObj
CAMS = ['agentview', 'robot0_eye_in_hand']                                              # in-cabinet D405 + wrist D405 (two depth streams fused: the cabinet camera cannot see the device when the arm occludes it; measured 2026-10-15 only 34-52% detected while active)
CIDS = {c: mujoco.mj_name2id(m, O.mjOBJ_CAMERA, c) for c in CAMS}
ZMIN = 0.07                                                                              # D405 minimum working distance
m.vis.global_.offwidth = max(m.vis.global_.offwidth, A.W); m.vis.global_.offheight = max(m.vis.global_.offheight, A.H)
rd = mujoco.Renderer(m, A.H, A.W)                                                        # a single renderer alternates depth/segmentation (with two EGL contexts interleaved with robosuite's own rendering, the segmentation readback gets mixed into the color buffer)
gname = lambda g: mujoco.mj_id2name(m, O.mjOBJ_GEOM, g) or ''
bname = lambda b: mujoco.mj_id2name(m, O.mjOBJ_BODY, b) or ''
# robot and piece geoms (self-model, known): for masking
self_geoms = np.array([g for g in range(m.ngeom) if gname(g).startswith(('robot0_', 'gripper0_')) or bname(m.geom_bodyid[g]).startswith(('robot0_', 'gripper0_'))
                       or m.geom_bodyid[g] in set(int(b) for b in env.cube_body_ids)], int)
SELF = np.zeros(m.ngeom + 1, bool); SELF[self_geoms] = True
arm_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, O.mjOBJ_JOINT, f'robot0_joint{j}')] for j in range(1, 7)]
cube_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, O.mjOBJ_JOINT, f'cube{i}_joint0')] for i in range(len(env.cube_body_ids))]
KP_BODIES = [mujoco.mj_name2id(m, O.mjOBJ_BODY, n) for n in ('robot0_link4', 'robot0_link5', 'robot0_link6', 'robot0_right_hand')]

def cam_rays(cid):
    f = 0.5 * A.H / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2); u, v = np.meshgrid(np.arange(A.W) + 0.5, np.arange(A.H) + 0.5)
    return np.stack([(u - A.W / 2) / f, -(v - A.H / 2) / f, -np.ones_like(u)], -1)          # camera frame (MuJoCo: looks along -z, y up); multiply by depth to get coordinates
RAYS = {c: cam_rays(CIDS[c]) for c in CAMS}
OPT = mujoco.MjvOption(); OPT.geomgroup[0] = 0; OPT.sitegroup[:] = 0                      # draw visual meshes only (group 1); no collision bodies, sites or control-target markers (invisible to a real camera)
for g in range(m.ngeom):
    if 'eef_target' in gname(g): m.geom_rgba[g][3] = 0.0
OPT.geomgroup[5] = 0
def _depth(cam, hide_self=False):
    """Move fully transparent geoms to the unrendered group 5; with hide_self also move the robot and pieces (real robot = depth rendered from own URDF/CAD at the known joint angles)"""
    a = m.geom_rgba[:, 3]; grp = m.geom_group.copy(); m.geom_group[a == 0] = 5
    if hide_self: m.geom_group[self_geoms] = 5
    rd.update_scene(d, camera=cam, scene_option=OPT); m.geom_group[:] = grp
    rd.enable_depth_rendering(); dep = rd.render().copy(); rd.disable_depth_rendering(); return dep
def perceive_frame(c_now):
    """Per camera: depth dep, depth without self dep_ns (self mask = dep closer than it), static background bg (device parked + self removed = empty-cabinet scan rendered at the current camera pose).
    Foreground = not self AND closer than the background by BG_EPS AND beyond the minimum working distance -> back-project to the world frame. No segmentation rendering (readback is garbled when interleaved with robosuite rendering, observed 2026-10-15)"""
    out, npix = [], 0
    deps = {c: (_depth(c), _depth(c, hide_self=True)) for c in CAMS}
    SETC[0] = park; env._sw_sync(); mujoco.mj_forward(m, d); bgs = {c: _depth(c, hide_self=True) for c in CAMS}
    SETC[0] = c_now; env._sw_sync(); mujoco.mj_forward(m, d)
    for c in CAMS:
        dep, dep_ns = deps[c]; is_self = binary_dilation(dep < dep_ns - 1e-3, iterations=DIL)
        fg = ~is_self & (dep < bgs[c] - BG_EPS) & (dep > ZMIN); npix += int(fg.sum())
        cid = CIDS[c]; out.append((RAYS[c][fg] * dep[fg][:, None]) @ d.cam_xmat[cid].reshape(3, 3).T + d.cam_xpos[cid])
    return np.concatenate(out, 0), npix
def voxel_down(P, rng):
    if len(P) == 0: return P
    k = np.floor(P / A.voxel).astype(np.int64); _, idx = np.unique(k, axis=0, return_index=True); P = P[idx]
    if len(P) > A.npts: P = P[rng.choice(len(P), A.npts, replace=False)]
    return P
def keypoints(pn_idx, carried):
    """Body keypoints: 4 link origins (forearm/wrist/hand) + 3 midpoints of adjacent links + 3 fingertips and the end-effector (4) + 1 carried piece (end-effector repeated if nothing is carried)"""
    L = [d.xpos[b].copy() for b in KP_BODIES]; mids = [(L[i] + L[i + 1]) / 2 for i in range(3)]
    tips = [d.xpos[rig.tt].copy(), d.xpos[rig.itb].copy(), d.xpos[rig.mtb].copy(), rig.eef()]
    pc = d.xpos[env.cube_body_ids[pn_idx]].copy() if (carried and pn_idx >= 0) else rig.eef()
    return np.stack(L + mids + tips + [pc]).astype(np.float32)                                # [12,3]

# ---- static background: device parked, robot and pieces moved out of view (real robot = one-off empty-cabinet scan at installation) ----
rig.restore_block(z, 0)
park = float(z['dev_coord'][0, 0]); dc_all = z['dev_coord'][:, 0]
env.sweep_y = lambda t=None, k=0, _c=[park]: _c[0]; SETC = env.sweep_y.__defaults__[2]
env._sw_sync(); mujoco.mj_forward(m, d)
self_leak = 0.0

nf = len(z['piece']); t0s = z['blk_t0']; nb = len(t0s) if not A.max_blocks else min(A.max_blocks, len(t0s))
rng = np.random.default_rng(0)
CL = np.zeros((nf, A.npts, 3), np.float16); NP = np.zeros(nf, np.int16); KP = np.zeros((nf, 12, 3), np.float32); DONE = np.zeros(nf, bool)
NPIX = np.zeros(nf, np.int32); SELF_FRAC = np.zeros(nf, np.float32)
for b in range(nb):
    st = rig.restore_block(z, b); pn = st['pn']; idx = st['idx']
    te = int(t0s[b + 1]) if b + 1 < len(t0s) else nf
    for t in range(int(t0s[b]), te):
        d.qpos[arm_adr] = z['joint_pos'][t]; d.qpos[rig.hq_adr] = z['hand_q'][t]
        if 0 <= idx < len(cube_adr): d.qpos[cube_adr[idx]:cube_adr[idx] + 3] = z['obj_pos'][t]
        SETC[0] = float(dc_all[t]); env._sw_sync(); mujoco.mj_forward(m, d)
        P, NPIX[t] = perceive_frame(float(dc_all[t]))
        P = voxel_down(P, rng); NP[t] = len(P); CL[t, :len(P)] = P
        carried = bool(z['dev_dist_piece'][t, 0] < 1.0) if z['dev_dist_piece'].shape[1] else False
        KP[t] = keypoints(idx, carried); DONE[t] = True
    print(f'block {b}/{nb} t<{te} npix_last {NPIX[te-1]}', flush=True)
np.savez_compressed(A.out, cloud=CL, npts=NP, kp=KP, done=DONE, npix=NPIX, self_frac=SELF_FRAC, dev_dist=z['dev_dist'][:, 0], dev_hit=z['dev_hit'][:, 0],
                    dev_coord=dc_all, dev_active=z['dev_active'][:, 0], dev_since=z['dev_since_onset'][:, 0], margin=float(z['meta_margin']) if 'meta_margin' in z else 0.025,
                    tag=str(z['meta_tag']), seed=int(z['meta_seed']), bg_self_leak=self_leak, H=A.H, W=A.W)
rig.env.close(); print('PERCEIVE_DONE bg_self_leak', round(self_leak, 4), 'seg_retries', 0)
