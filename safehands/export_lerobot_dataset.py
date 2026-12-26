"""piper_stage_v2 pkl -> LeRobot dataset (GR00T N1.5 input format, 12-dim action schema).
schema (fixed 2026-08-23):
  observation.images.agentview / wrist : 256^2, video encoded
  observation.state (17,) = [eef_xyz(3), approach axis(3), 11 hand joint angles]
  action (12,) = [arm 6 (OSC normalized increments), hand 6 (thumb opposition ch, thumb/index/middle/ring position targets rad, pinky curl)]
  task = shape word x depth word instruction (per segment)
Usage: python export_lerobot_v2.py [SRC, default piper_stage_v2] [successful segments only]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, io, pickle, shutil
import numpy as np
from pathlib import Path
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset
# force H.264 encoding (2026-08-23: av12 in the groot env lacks libsvtav1; and GR00T's reader ffmpeg4.4 cannot decode AV1 anyway)
from lerobot.datasets import video_utils as _vu
_orig_encode = _vu.encode_video_frames
def _encode_h264(imgs_dir, video_path, fps, vcodec='libsvtav1', **kw):
    kw.pop('crf', None); kw.pop('g', None)
    return _orig_encode(imgs_dir, video_path, fps, vcodec='h264', g=2, crf=18, **kw)
_vu.encode_video_frames = _encode_h264
import lerobot.datasets.lerobot_dataset as _ld
_ld.encode_video_frames = _encode_h264

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else hb_data('piper_stage_v2'))
ROOT = Path(os.environ.get('EXPORT_ROOT', hb_out('lerobot/piper_cavity_abs6')))
REPO_ID = 'afr/piper_cavity_12d'
HW = 256

FEATURES = {
    'observation.images.agentview': {'dtype': 'video', 'shape': (HW, HW, 3), 'names': ['height', 'width', 'channel']},
    'observation.images.wrist':     {'dtype': 'video', 'shape': (HW, HW, 3), 'names': ['height', 'width', 'channel']},
    'observation.state': {'dtype': 'float32', 'shape': (20,),
        'names': ['eef_x', 'eef_y', 'eef_z', 'ax_x', 'ax_y', 'ax_z', 'row_x', 'row_y', 'row_z',
                  'thumb_meta', 'thumb_prox', 'thumb_dist', 'index_prox', 'index_dist',
                  'middle_prox', 'middle_dist', 'ring_prox', 'ring_dist', 'pinky_prox', 'pinky_dist']},
    'action': {'dtype': 'float32', 'shape': (15,),
        'names': ['tx', 'ty', 'tz', 'tax', 'tay', 'taz', 'trx', 'try', 'trz',
                  'h_thumb_meta', 'h_thumb', 'h_index', 'h_middle', 'h_ring', 'h_pinky']},   # arm 6 = absolute target pose (2026-09-02, mainstream GR00T convention)
}

if ROOT.exists():
    shutil.rmtree(ROOT)
ds = LeRobotDataset.create(REPO_ID, fps=20, features=FEATURES, root=ROOT)

files = sorted(SRC.glob('ep*.pkl'))
print(f'{len(files)} segments to export')
tot_frames = 0; noop_total = 0
for fi, f in enumerate(files):
    d = pickle.load(open(f, 'rb'))
    T = len(d['action'])
    st = np.asarray(d['state'], np.float32)                # (T,13): eef3+gzv3+gq1+zeros6
    hq = np.asarray(d['hand_q'], np.float32)               # (T,11)
    R9 = np.asarray(d['eef_rot'], np.float32)                # (T,9) row-major 3x3; column 2 = approach axis, column 0 = palm row axis (6-DoF completion, 2026-09-05)
    row3 = R9.reshape(-1, 3, 3)[:, :, 0]
    state17 = np.concatenate([st[:, :6], row3, hq], axis=1)  # (T,20): pos3+axis3+row3+hand11
    act = np.asarray(d['action'], np.float32)              # (T,12)
    # absolute actions (control-issue branch): the arm 6 dims become the "next-frame eef pose" (xyz + approach axis, from the first 6 state dims), errors do not accumulate along the trajectory
    _st6 = np.asarray(d['state'], np.float32)[:, :6]
    # look-ahead labels (2026-09-03, fixes the fixed-point problem): target at step t = pose of the first frame ahead on the trajectory that is >=LA_MIN from the current one;
    #   if no such frame before segment end, take the last frame. 62% of the "next frame <2mm" dwell labels became self-locking fixed points under absolute actions (confirmed at start, after closing, and before the slot)
    LA_MIN = float(os.environ.get('LA_MIN', '0.005'))
    _pos = _st6[:, :3]; _idx = np.arange(T)
    for t in range(T):
        far = np.where(np.linalg.norm(_pos[t+1:] - _pos[t], axis=1) >= LA_MIN)[0]
        _idx[t] = (t + 1 + far[0]) if len(far) else (T - 1)
    _nxt = np.concatenate([_st6[_idx], row3[_idx]], axis=1)   # (T,9): target pos3+axis3+row3 (same look-ahead frame)
    act = np.concatenate([_nxt, act[:, 6:]], axis=1)       # (T,15)
    # v7 (2026-10-07) no-op frame filtering: frames where the arm is still (<NOOP_D) and the hand command unchanged (<NOOP_H) are dropped (fixed points at close-lock / seating wait; cause of v6's pickup self-lock 12/60 and the x14 seating still frames);
    #   look-ahead labels are computed on the full trajectory first, filtering only drops frames without changing labels; NOOP_PHASES restricts the phases (default all phases, same as OFT *_no_noops)
    _hc = np.asarray(d['hand_ctrl'], np.float32); _ph = np.asarray(d['phase'])
    _dd = np.r_[np.linalg.norm(np.diff(_pos, axis=0), axis=1), 1.0]
    _dh = np.r_[np.abs(np.diff(_hc, axis=0)).max(axis=1), 1.0]
    _noop = (_dd < float(os.environ.get('NOOP_D', '0.0003'))) & (_dh < float(os.environ.get('NOOP_H', '0.01')))
    _phs = os.environ.get('NOOP_PHASES', '')
    if _phs: _noop &= np.isin(_ph, _phs.split(','))
    keep = np.where(~_noop)[0]
    if len(keep) < 10: keep = np.arange(T)
    noop_total += int(_noop.sum())
    for t in keep:
        ds.add_frame({
            'observation.images.agentview': np.asarray(Image.open(io.BytesIO(d['img_agentview'][t]))),
            'observation.images.wrist':     np.asarray(Image.open(io.BytesIO(d['img_wrist'][t]))),
            'observation.state': state17[t],
            'action': act[t],
        }, task=d['instr'])
    ds.save_episode()
    tot_frames += len(keep)
    if (fi + 1) % 20 == 0:
        print(f'  {fi+1}/{len(files)} segments, {tot_frames} frames so far', flush=True)
print(f'done: {len(files)} episodes / {tot_frames} frames (no-op frames removed {noop_total}) -> {ROOT}')
