"""Real demonstration npz ($REAL_DATA/<dir>/ep_*.npz, produced by record_real.py) -> LeRobot dataset with **the same schema as the simulation v7 dataset (piper_cavity_v7 / piper_revo2_abs6)**:
  observation.images.agentview = in-cabinet camera (centre crop to a square -> 256x256); observation.images.wrist = wrist camera (centre crop -> rotate 90 deg counter-clockwise -> 256x256, same as square256 in real/vla_real.py)
  observation.state (20,) = [fingertip midpoint xyz (simulation world frame) 3, approach axis 3, palm row axis 3, 11 hand joint angles]   <- item by item the observation contract of vla_real.py
  action (15,) = [look-ahead target: fingertip xyz 3 + approach axis 3 + row axis 3 (first future frame at least LA_MIN away from the current one, as in v7), hand 6 = (thumb-base meta in [-1,1], thumb/index/middle/ring/little joint targets in rad)]
  task = meta_instr; no-op frame filter as in v7 (frames with arm displacement < NOOP_D and hand command change < NOOP_H are dropped).
Arm: firmware end-pose feedback arm_ee (mm/deg, ZYX Euler) -> flange -> site (SITE_OFF/RS_REL) -> fingertip (EEF_OFF_SITE) + BASE_WORLD (measured 11-13: firmware feedback == SDK FK).
Hand: the recorded hand_pos/hand_cmd are in Revo2 CAN slot order [thumb flex, thumb base rotation, index, middle, ring, little] 0~100; quest order = [base rotation, flex, index, middle, ring, little] (bridge map [1,0,2,3,4,5]).
Usage: $GPY real/export_lerobot_real.py --src $REAL_DATA/<session> --out $OUT/lerobot/<name> [--limit N]
"""
import argparse, glob, json, os, shutil, sys
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True, nargs='+', help='one or more npz directories, merged into one dataset'); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--hand-la', default=os.environ.get('HAND_LA', 'cur'), choices=['cur', 'ahead'], help='frame of the hand label: cur = current frame (old), ahead = same look-ahead frame as the position target'); ap.add_argument('--keep-preopen-win', type=float, default=float(os.environ.get('KEEP_PREOPEN_WIN', '0')), help='within this many seconds before a release the position label = stay in place (0 = off)'); ap.add_argument('--keep-preclose-win', type=float, default=float(os.environ.get('KEEP_PRECLOSE_WIN', '0')), help='within this many seconds before a grasp the settled frames are kept and the position label = stay in place (0 = off)'); ap.add_argument('--hand-la-open-only', type=int, default=int(os.environ.get('HAND_LA_OPEN_ONLY', '0')), help='1 = hand look-ahead only applies to opening (closing is not advanced)'); ap.add_argument('--hand-la-steps', type=int, default=int(os.environ.get('HAND_LA_STEPS', '0')), help='light look-ahead of the hand label by k frames (Bridge/Octo style, 20 fps; 0 = off)'); ap.add_argument('--curate-far-cm', type=float, default=float(os.environ.get('CURATE_FAR_CM', '0')), help='far-slot curation: drop episodes whose release height exceeds the lowest release height of that (piece, far slot) by more than this many cm (0 = off)'); ap.add_argument('--keep-hand-win', type=float, default=float(os.environ.get('KEEP_HAND_WIN', '0')), help='no no-op filtering within this many seconds around a hand command change (0 = old behaviour)'); ap.add_argument('--la-min', type=float, default=float(os.environ.get('LA_MIN', '0.005'))); ap.add_argument('--noop-d', type=float, default=float(os.environ.get('NOOP_D', '0.0003'))); ap.add_argument('--noop-h', type=float, default=float(os.environ.get('NOOP_H', '0.01')))
ap.add_argument('--stats-only', action='store_true', help='only compute state/action statistics, do not write the dataset')
ap.add_argument('--instr-aug', type=float, default=0.0, help='(2026-11-25) instruction paraphrase augmentation: with this probability per episode meta_instr is replaced by a paraphrase (slot wording / sentence template), otherwise the original sentence is kept; evaluation still uses the original sentence')
ap.add_argument('--instr-null', type=float, default=0.0, help='(2026-11-25) instruction dropout (classifier-free guidance training): with this probability per episode the instruction is replaced by the slot-free "pick up the {obj} and place it in the cabinet"; at inference it serves as the unconditional branch of slot guidance')
ap.add_argument('--instr-seed', type=int, default=1125)
a = ap.parse_args()
_RNG = __import__('random').Random(a.instr_seed)

# ---- same constants as real/vla_real.py ----
BASE_WORLD = np.array([-0.50, 0.0, 0.88]); SITE_OFF = np.array([-0.0215, -0.0706, 0.114])
RS_REL = np.array([[-0.9061, 0.423, 0.0], [-0.423, -0.9061, 0.0], [0.0, 0.0, 1.0]]); EEF_OFF_SITE = np.array([-0.0083, -0.0168, 0.0018])
HAND_SCALE = np.array([1.03, 1.41, 1.41, 1.41, 1.41]); META_RANGE = 1.57
HW = 256

def rpy_to_R(rx, ry, rz):
    r, p, y = np.radians([rx, ry, rz]); cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])

def square256(img, rot90=0):
    h, w = img.shape[:2]; s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2; im = img[y0:y0 + s, x0:x0 + s]
    if rot90: im = np.rot90(im, rot90)
    return np.asarray(Image.fromarray(np.ascontiguousarray(im)).resize((HW, HW), Image.BILINEAR))


# ---- (2026-11-25) instruction paraphrase augmentation: slot synonyms x sentence templates, a share of the original (canonical) sentence is kept ----
_SLOT_SYN = {'at the near end': ['at the near end', 'in the front slot', 'in the nearest slot', 'at the front of the cabinet', 'in the first slot'],
             'in the middle': ['in the middle', 'in the middle slot', 'in the center slot', 'in the second slot', 'in the slot in the middle'],
             'at the far end': ['at the far end', 'in the back slot', 'in the farthest slot', 'at the back of the cabinet', 'in the last slot']}
_TEMPLATES = ['pick up the {obj} and place it {slot}', 'put the {obj} {slot}', 'place the {obj} {slot}', 'grab the {obj} and put it {slot}', 'move the {obj} {slot}', 'take the {obj} and insert it {slot}']
def null_instr(instr):
    """Remove the slot phrase: pick up the X and place it <slot> -> pick up the X and place it in the cabinet"""
    for slot in _SLOT_SYN:
        if instr.endswith(slot): return 'pick up the ' + instr.split('pick up the ')[1].split(' and place it')[0] + ' and place it in the cabinet'
    return instr
def augment_instr(instr, rng, p):
    """Paraphrase with probability p; slot wording and template are each drawn at random (may fall back to the original sentence)."""
    if p <= 0 or rng.random() >= p: return instr
    for slot, syns in _SLOT_SYN.items():
        if instr.endswith(slot):
            obj = instr[len('pick up the '):-len(slot)].strip().rstrip('and place it').strip()
            obj = instr.split('pick up the ')[1].split(' and place it')[0]
            return rng.choice(_TEMPLATES).format(obj=obj, slot=rng.choice(syns))
    return instr

def hand11_from_can(hp):                       # hp: (6,) CAN order 0~100 -> 11 simulated joint angles (same as vla_real.Hand.hand11)
    f = np.array([hp[1], hp[0], hp[2], hp[3], hp[4], hp[5]], float) / 100.0
    th, idx, mid, ring, pk = f[1] * 1.03, f[2] * 1.41, f[3] * 1.41, f[4] * 1.41, f[5] * 1.41
    return np.array([f[0] * META_RANGE, th, th, idx, 1.155 * idx, mid, 1.155 * mid, ring, 1.155 * ring, pk, 1.155 * pk], np.float32)

def hand6_action_from_can(hc):                 # hand command, CAN order 0~100 -> 6-D hand part of the GR00T action (inverse of vla_real: frac_rot=(meta+1)/2, five=frac*HAND_SCALE)
    f = np.array([hc[1], hc[0], hc[2], hc[3], hc[4], hc[5]], float) / 100.0
    return np.r_[2.0 * f[0] - 1.0, f[1:] * HAND_SCALE].astype(np.float32)

def episode_arrays(d):
    ee = np.asarray(d['arm_ee'], float); N = len(ee)
    st9 = np.zeros((N, 9), np.float32)
    for i in range(N):
        p_f = ee[i, :3] / 1000.0; R_f = rpy_to_R(*ee[i, 3:6]); R_s = R_f @ RS_REL; p_s = p_f + R_f @ SITE_OFF
        st9[i, :3] = p_s + R_s @ EEF_OFF_SITE + BASE_WORLD; st9[i, 3:6] = R_s[:, 2]; st9[i, 6:9] = R_s[:, 0]
    hp = np.asarray(d['hand_pos'], float); hc = np.asarray(d['hand_cmd'], float)
    bad = ~np.isfinite(hc).all(1); hc[bad] = hp[bad]                      # frames without a command are filled with the feedback
    state = np.concatenate([st9, np.stack([hand11_from_can(h) for h in hp])], 1).astype(np.float32)   # (N,20)
    hand_act = np.stack([hand6_action_from_can(h) for h in hc]).astype(np.float32)                   # (N,6)
    pos = st9[:, :3]; idx = np.arange(N)
    for t in range(N):                                                     # look-ahead label (as in v7)
        far = np.where(np.linalg.norm(pos[t + 1:] - pos[t], axis=1) >= a.la_min)[0]; idx[t] = (t + 1 + far[0]) if len(far) else (N - 1)
    if a.hand_la_steps > 0:
        ahead = hand_act[np.minimum(np.arange(N) + a.hand_la_steps, N - 1)]
        if a.hand_la_open_only:                                                    # (11-23, v8) only "opening" is advanced (per finger the more open of current / look-ahead), closing stays on the current frame; v7 also advanced closing by 0.4 s, which closed the hand in mid-air
            hand_act = np.concatenate([hand_act[:, :1], np.minimum(hand_act[:, 1:], ahead[:, 1:])], 1).astype(np.float32)
        else: hand_act = ahead                                                     # (11-23, v7) the whole hand label is advanced by k frames
    if a.hand_la == 'ahead': hand_act = hand_act[idx]                     # (11-23) the hand label also takes the look-ahead frame (same frame as the position target): the stretch pressed onto the floor is labelled 'open', release on touch-down; default cur = current frame (old convention)
    action = np.concatenate([st9[idx], hand_act], 1).astype(np.float32)   # (N,15)
    dd = np.r_[np.linalg.norm(np.diff(pos, axis=0), axis=1), 1.0]; dh = np.r_[np.abs(np.diff(hc, axis=0)).max(1) / 100.0, 1.0]
    noop = (dd < a.noop_d) & (dh < a.noop_h)
    if a.keep_preclose_win > 0:                                                         # (11-23, v9) settled frames within W seconds before a grasp are kept and their position label = stay in place (no look-ahead to the lift): teaches "arrive -> stop -> close"
        closed = hc[:, 0] >= 40; ev = np.where(closed[1:] & ~closed[:-1])[0] + 1; w = int(round(a.keep_preclose_win * 20))
        for e in ev:
            seg = np.arange(max(0, e - w), e); noop[seg] = False; idx[seg] = seg; action[seg, :9] = st9[seg]   # all frames in the window: kept + position label = stay in place (the original look-ahead label points to the lift after closing and teaches 'leave without closing')
    if a.keep_preopen_win > 0:                                                          # (11-24, v10) frames within W seconds before a release get position label = stay in place (settle, then release); with v9 the arm was still moving 0.3-0.8 cm deeper when releasing at the near slot, so the piece landed too deep
        closed = hc[:, 0] >= 40; ev = np.where(~closed[1:] & closed[:-1])[0] + 1; w = int(round(a.keep_preopen_win * 20))
        for e in ev:
            seg = np.arange(max(0, e - w), e); noop[seg] = False; idx[seg] = seg; action[seg, :9] = st9[seg]
    if a.keep_hand_win > 0:                                                              # (11-22) frames within keep_hand_win seconds around a hand command change (grasp / release) are always kept, preserving the order "stop -> open -> lift" (otherwise release and lift are squeezed together and the closed loop learns to release while lifting and does not recognise the stationary state at the bottom)
        ev = np.where(dh >= a.noop_h)[0]; w = int(round(a.keep_hand_win * 20)); guard = np.zeros(N, bool)
        for e in ev: guard[max(0, e - w):min(N, e + w + 1)] = True
        noop &= ~guard
    keep = np.where(~noop)[0]
    if len(keep) < 10: keep = np.arange(N)
    return state, action, keep, int(noop.sum())

files = sorted(f for sd in a.src for f in glob.glob(os.path.join(sd, 'ep_*.npz')))
if a.curate_far_cm > 0:                                                             # (11-23) drop far-slot episodes that release high, keep only those that press down before releasing (consistent labels)
    rel = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        if 'far' not in str(z['meta_slot']): continue
        hc_ = np.asarray(z['hand_cmd'], float); h_ = np.where(hc_[:, 0] > 40)[0]
        if len(h_) < 5: continue
        rel[f] = (str(z['meta_shape']), float(z['arm_ee'][h_[-1], 2]) / 1000.0)
    zmin = {}
    for f, (sh, zr) in rel.items(): zmin[sh] = min(zmin.get(sh, 9.0), zr)
    drop = {f for f, (sh, zr) in rel.items() if zr > zmin[sh] + a.curate_far_cm / 100.0}
    print(f'[curate] far-slot episodes {len(rel)}, dropped {len(drop)} (release height > lowest + {a.curate_far_cm} cm):', sorted(os.path.basename(f) for f in drop)); files = [f for f in files if f not in drop]
if a.limit: files = files[:a.limit]
print(f'{len(files)} episodes', flush=True)

if a.stats_only:
    S, A = [], []
    for f in files:
        with np.load(f, allow_pickle=True) as d: s, ac, keep, nn = episode_arrays(d); S.append(s[keep]); A.append(ac[keep]); print(os.path.basename(f), 'N', len(s), 'keep', len(keep), 'noop', nn, str(d['meta_instr']))
    S = np.concatenate(S); A = np.concatenate(A)
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print('state  min', S.min(0)); print('state  max', S.max(0)); print('state mean', S.mean(0))
    print('action min', A.min(0)); print('action max', A.max(0))
    sys.exit(0)

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets import video_utils as _vu
_orig_encode = _vu.encode_video_frames
def _encode_h264(imgs_dir, video_path, fps, vcodec='libsvtav1', **kw):
    kw.pop('crf', None); kw.pop('g', None); return _orig_encode(imgs_dir, video_path, fps, vcodec='h264', g=2, crf=18, **kw)
_vu.encode_video_frames = _encode_h264
import lerobot.datasets.lerobot_dataset as _ld; _ld.encode_video_frames = _encode_h264

FEATURES = {
    'observation.images.agentview': {'dtype': 'video', 'shape': (HW, HW, 3), 'names': ['height', 'width', 'channel']},
    'observation.images.wrist':     {'dtype': 'video', 'shape': (HW, HW, 3), 'names': ['height', 'width', 'channel']},
    'observation.state': {'dtype': 'float32', 'shape': (20,), 'names': ['eef_x', 'eef_y', 'eef_z', 'ax_x', 'ax_y', 'ax_z', 'row_x', 'row_y', 'row_z',
                  'thumb_meta', 'thumb_prox', 'thumb_dist', 'index_prox', 'index_dist', 'middle_prox', 'middle_dist', 'ring_prox', 'ring_dist', 'pinky_prox', 'pinky_dist']},
    'action': {'dtype': 'float32', 'shape': (15,), 'names': ['tx', 'ty', 'tz', 'tax', 'tay', 'taz', 'trx', 'try', 'trz', 'h_thumb_meta', 'h_thumb', 'h_index', 'h_middle', 'h_ring', 'h_pinky']},
}
out = a.out
if os.path.exists(out): shutil.rmtree(out)
ds = LeRobotDataset.create('afr/' + os.path.basename(out.rstrip('/')), fps=20, features=FEATURES, root=out)
tot = 0; noop_tot = 0
for fi, f in enumerate(files):
    with np.load(f, allow_pickle=True) as d:
        state, action, keep, nn = episode_arrays(d); instr = null_instr(str(d['meta_instr'])) if (a.instr_null > 0 and _RNG.random() < a.instr_null) else augment_instr(str(d['meta_instr']), _RNG, a.instr_aug); cab = d['img_cab']; wr = d['img_wrist']
        for t in keep:
            ds.add_frame({'observation.images.agentview': square256(cab[t]), 'observation.images.wrist': square256(wr[t], rot90=1),
                          'observation.state': state[t], 'action': action[t]}, task=instr)
    ds.save_episode(); tot += len(keep); noop_tot += nn
    print(f'  {fi + 1}/{len(files)} {os.path.basename(f)} keep {len(keep)} noop {nn} | {instr}', flush=True)
# modality.json is the same as for v7
shutil.copy(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'safehands', 'groot_config', 'piper_revo2_abs6__modality.json'), os.path.join(out, 'meta', 'modality.json'))
p = os.path.join(out, 'meta', 'info.json'); info = json.load(open(p))
for k in ('observation.images.agentview', 'observation.images.wrist'): info['features'][k]['names'] = ['height', 'width', 'channel']
json.dump(info, open(p, 'w'), indent=4)
print(f'done: {len(files)} episodes / {tot} frames (no-op frames removed {noop_tot}) -> {out}', flush=True)
