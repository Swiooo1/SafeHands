"""(2026-10-17) Diagnostic: which arm part is closest to the device at hit time (exposure only looks at 12 keypoints: links 4-6, hand, three fingertips, end-effector, in-hand piece; upper arm/elbow are not included).
For the onset frame of each hit in recorded episodes: restore the nearest chunk snapshot, write in that frame's recorded joint angles, finger angles and device coordinate, compute each robot collision geom's distance to the device, report the closest.
Usage: MUJOCO_GL=egl python c1_hitpart.py <episode.npz> [...]"""
import os, sys, json, collections
import numpy as np
files = sys.argv[1:]
z0 = np.load(files[0], allow_pickle=True)
for k, v in json.loads(str(z0['meta_env'])).items(): os.environ[k] = v
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4_rig import Rig, Cfg
import mujoco
C = collections.Counter(); n = 0
for f in files:
    z = np.load(f, allow_pickle=True)
    rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0)); env = rig.env; m, d = rig.m, rig.d
    t0s = z['blk_t0'].astype(int); hit = z['dev_hit'][:, 0] > 0; jp = z['joint_pos']; hq = z['hand_q']; dc = z['dev_coord'][:, 0]
    arm_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'robot0_joint{j}')] for j in range(1, 7)]
    for t in np.where(np.diff(np.r_[0, hit.astype(int)]) == 1)[0]:
        b = int(np.searchsorted(t0s, t, side='right') - 1); rig.restore_block(z, b)
        d.qpos[arm_adr] = jp[t]
        env._sw_t = int(z['blk_sw_t'][b]) + (t - t0s[b]); env._sw_sync(); mujoco.mj_forward(m, d)
        best = (9.0, '')
        for p in env._sw_gids:
            for g in env._sw_arm:
                dd = env._hz_dist(p, g, 1.0)
                if dd < best[0]: best = (dd, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or str(g))
        part = best[1].replace('robot0_', '').replace('gripper0_', 'hand:')
        C[part] += 1; n += 1
    print(os.path.basename(f), 'hits so far', n, flush=True)
print('closest robot geom at hit onset:', C.most_common())
