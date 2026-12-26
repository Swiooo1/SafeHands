"""(2026-10-30) Prerequisite of improvement (2) (exposure-style interface): the 12 arm keypoints kp0 at the decision point of primitive samples (kp0 of policy samples is already in c2_perc). Computed with the same protocol as c1_primdata after restoring the chunk-boundary snapshot.
Usage: MUJOCO_GL=egl python wm_kp_prim.py   output $OUT/wm_retest/kp0/<src> (one file per source episode, keys = '<src>_b<block>'); exits with code 3 after 6 episodes, rerun until KP_DONE"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); k1 = D['kind'] == 1
todo = {}
for s, b in set(zip(D['src'].astype(str)[k1], D['block'][k1].tolist())): todo.setdefault(s, set()).add(b)
OD = hb_out('wm_retest/kp0'); os.makedirs(OD, exist_ok=True); n_seg = 0   # (2026-10-30) one file per episode, at most 6 episodes per process (the env leaks memory); an outer loop restarts the process
for gi, (s, bs) in enumerate(sorted(todo.items())):
    if os.path.exists(f'{OD}/{s}'): continue
    if n_seg >= 6: print('BATCH_EXIT', flush=True); sys.exit(3)
    n_seg += 1; out = {}; tag = s.rsplit('_', 1)[0]; z = np.load(hb_out(f'c1_fix5/egh_nscl/{tag}/{s}'), allow_pickle=True)
    for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v
    from v4_rig import Rig, Cfg
    from c2_expo import keypoints
    rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0))
    for b in sorted(bs):
        st = rig.restore_block(z, b); i = st['idx']; out[f'{s}|{b}'] = keypoints(rig, bool(rig.touching(i)), i).astype(np.float32)
    np.savez(f'{OD}/{s}', **{k.replace('|', '_b'): v for k, v in out.items()}); rig.env.close(); del rig; print(gi + 1, len(todo), s, flush=True)
print('KP_DONE', len(os.listdir(OD)))
