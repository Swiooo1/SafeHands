"""E9 overhead (2026-10-19): compute time per chunk decision of the final shield. Restore shield decision chunks and pass-through chunks from closed-loop episodes and time separately:
(1) device state + keypoints + policy-chunk risk (done every chunk); (2) path prediction + exposure + hazard head for the 6 ladder candidates (only when the policy chunk is judged hazardous). CPU single thread, as deployed.
Usage: MUJOCO_GL=egl python c1_overhead.py"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, glob, time, numpy as np
os.environ.update(REC_IMAGES='0', EGH_HB='clear', EGH_NOSLOW='1', PRIM_GRIP='chunk', PRIM_SMOOTH='1', PRIM_BACK='away_h', PRIM_OCC=hb_out('c2/occ_memory_t400.npz'), OMP_NUM_THREADS='1')
fs = [sorted(glob.glob(hb_out(f'c1_fix5/egh_nscl/{c}/*.npz')))[0] for c in ('door_trig', 'flap_dwell', 'hang_trig')]
z0 = np.load(fs[0], allow_pickle=True)
for k, v in json.loads(str(z0['meta_env'])).items(): os.environ[k] = v
sys.path.insert(0, '.'); import torch; torch.set_num_threads(1)
from safety_layer_v4 import Layer, LADDER
from v4_rig import Rig, Cfg
from c2_expo import keypoints
T1, T2, TP = [], [], []
for f in fs:
    z = np.load(f, allow_pickle=True); tag = str(z['meta_tag']); os.environ['PRIM_DEV'] = tag.split('_')[0]
    lay = Layer('egh', tag=tag, egh_heads=hb_out('c2/heads_rt400s2')); rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0)); rig.record_images = False
    L = json.loads(str(z['meta_layer_log'])); bs = [b for b, e in enumerate(L) if e.get('phase') == 'egh'][:10] + [b for b, e in enumerate(L) if 'r_pi' in e and e.get('act') == 'cont'][:10]
    for b in bs:
        st = rig.restore_block(z, b); i = st['idx']; c = np.asarray(z['blk_vla_chunk'][b], np.float32)[:16, :3]
        t = time.perf_counter(); ds = lay.dev_state(rig); tau = int(ds['since']); carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef()
        r_pi = float(lay._egh_risk(kp0, eef0, [c], max(tau, 1), ds['active'])[0]); T1.append(time.perf_counter() - t)
        t = time.perf_counter(); names = [k for k in LADDER if k not in ('release', 'slow')]; Tt = [lay._egh_target(rig, eef0, k, c) for k in names]; rk = lay._egh_risk(kp0, eef0, Tt, max(tau, 1), ds['active']); T2.append(time.perf_counter() - t)
        t = time.perf_counter(); lay._hb_wait(kp0, max(tau, 1), r_pi, ds); TP.append(time.perf_counter() - t)
    rig.env.close()
ms = lambda a: f'median {1000*np.median(a):.2f} ms, 95% {1000*np.percentile(a,95):.2f} ms'
print(f'every chunk (device state + keypoints + policy-chunk risk): {ms(T1)}')
print(f'added when hazardous (6 candidate path predictions + exposure + hazard head): {ms(T2)}')
print(f'hand-back check (wait-until-clear, occupancy memory lookup): {ms(TP)}')
print(f'worst-case chunk total ~ {1000*(np.percentile(T1,95)+np.percentile(T2,95)+np.percentile(TP,95)):.1f} ms; chunk = 16 frames @20 Hz = 800 ms; VLA inference not included. n={len(T1)}')
