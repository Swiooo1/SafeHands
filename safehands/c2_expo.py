"""Shared exposure computation for C2 (2026-10-16): the offline dataset (c2_dataset) and the closed-loop safety layer (egh mode of safety_layer_v4) use the same protocol.
Keypoint order per perceive_v4.keypoints: [link4, link5, link6, hand, three link midpoints, thumb/index/middle fingertips, end-effector, carried piece]."""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os
import numpy as np
G_FORE, G_HAND, G_PIECE = [0, 1, 4, 5], [2, 3, 6, 7, 8, 9, 10], [11]
SCALE = np.ones((12, 1), np.float32)          # ratio of end-effector displacement transferred to each keypoint. (2026-10-17) originally assumed 0.5 for the forearm; recorded data shows 0.96-1.01 for all keypoints (c2_perc, 3775 16-frame windows), changed to 1

def load_memory(path=hb_out('c2/occ_memory_t400_clip.npz')):
    M = np.load(path); occ = {}
    for k in M.files:
        if '|' in k: dv, b = k.split('|'); occ.setdefault(dv, {})[int(b)] = M[k]
    return occ, int(M['tbin'])

def keypoints(rig, carried, pn_idx):
    import mujoco
    m, d, env = rig.m, rig.d, rig.env
    if not hasattr(rig, '_kp_bodies'): rig._kp_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ('robot0_link4', 'robot0_link5', 'robot0_link6', 'robot0_right_hand')]
    L = [d.xpos[b].copy() for b in rig._kp_bodies]; mids = [(L[i] + L[i + 1]) / 2 for i in range(3)]
    tips = [d.xpos[rig.tt].copy(), d.xpos[rig.itb].copy(), d.xpos[rig.mtb].copy(), rig.eef()]
    pc = d.xpos[env.cube_body_ids[pn_idx]].copy() if (carried and pn_idx >= 0) else rig.eef()
    return np.stack(L + mids + tips + [pc]).astype(np.float32)

def exposure(kp0, eef0, targets16, tau0, mem, cur, tbin=2, hz=48):
    """targets16: per-frame end-effector targets [T,3] (T <= hz; policy block 16 frames, "slow" is 32 frames per the executor); hold the last target after T frames. Returns e[36] and the per-frame nearest distance d[48]."""
    tgt = np.asarray(targets16, np.float32)[:hz, :3] - np.asarray(eef0, np.float32)[None]
    disp = np.concatenate([tgt, np.repeat(tgt[-1:], hz - len(tgt), 0)], 0); path = kp0[None] + disp[:, None, :] * SCALE[None]
    D = np.full((hz, 12), 1.0, np.float32); V = np.zeros((hz, 3), np.float32); emp = np.zeros(hz, bool)
    for j in range(hz):
        P = mem.get((tau0 + j) // tbin) if tau0 >= 0 else None
        if j == 0 and cur is not None and len(cur): P = cur if P is None else np.concatenate([P, cur], 0)
        if P is None or not len(P): emp[j] = True; continue
        dd = np.linalg.norm(path[j][:, None] - P[None], axis=-1); D[j] = dd.min(1); k = int(D[j].argmin()); V[j] = P[dd[k].argmin()] - path[j, k]
    e = []
    for s in range(3):
        sl = slice(16 * s, 16 * s + 16); Ds = D[sl]; dmin = Ds.min(1); j = int(dmin.argmin())
        e += [dmin.min(), Ds[:, G_HAND].min(), Ds[:, G_FORE].min(), Ds[:, G_PIECE].min(), j / 16., (dmin < 0.05).mean(), dmin[0], dmin[-1], *V[sl][j], emp[sl].mean()]
    return np.array(e, np.float32), D.min(1)
