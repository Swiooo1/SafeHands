"""pi0.5 readout adaptation, step 2a: policy-chunk samples from no-shield episodes (same recipe as c2_dataset_rt.py: decision frame t0-1,
1 <= tau <= tmax, label = true violation within 48 frames), keypoints restored from the block snapshots (as wm_kp_prim.py).
At most 6 episodes per process (env leaks memory); the caller loops until KP_DONE.
usage: MUJOCO_GL=egl python wm_adapt_kp.py <episode_root> <out_dir>"""
import os, sys, glob, json, numpy as np
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
os.chdir(HB_DIR)
root, OD = sys.argv[1], sys.argv[2]; os.makedirs(OD, exist_ok=True); TMAX = 400; n_seg = 0
from c2_expo import load_memory, exposure, keypoints
MEM, TB = load_memory(hb_out('c2/occ_memory_t400_clip.npz'))
files = sorted(glob.glob(f'{root}/*_trig/*.npz'))
for gi, f in enumerate(files):
    b = os.path.basename(f); out = f'{OD}/{b}'
    if os.path.exists(out): continue
    if n_seg >= 6: print('BATCH_EXIT', flush=True); sys.exit(3)
    n_seg += 1; z = np.load(f, allow_pickle=True); dv = b.split('_')[0]; mem = MEM.get(dv, {})
    for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v
    from v4_rig import Rig, Cfg
    rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0)); hit = z['dev_hit'][:, 0]; nf = len(hit); R = {k: [] for k in ('e', 'zeta', 'H', 'block', 'kp')}
    for bb, t0 in enumerate(z['blk_t0']):
        t0 = int(t0); td = t0 - 1
        if td < 0: continue
        tau = int(z['dev_since_onset'][td, 0])
        if z['blk_exec'][bb] != 0 or not (1 <= tau <= TMAX) or t0 + 48 > nf: continue
        st = rig.restore_block(z, bb); i = st['idx']; kp = keypoints(rig, bool(rig.touching(i)), i).astype(np.float32)
        e, _ = exposure(kp, z['eef_pos'][td], z['blk_vla_chunk'][bb][:16, :3], tau, mem, None, TB)
        R['e'].append(e); R['zeta'].append(np.array([tau / 200., float(z['dev_active'][td, 0])], np.float32)); R['H'].append(int(hit[t0:t0 + 48].any())); R['block'].append(bb); R['kp'].append(kp)
    np.savez(out, e=np.array(R['e'], np.float32).reshape(-1, 36), zeta=np.array(R['zeta'], np.float32).reshape(-1, 2), H=np.array(R['H'], np.int8), block=np.array(R['block'], int), kp=np.array(R['kp'], np.float32), seed=int(z['meta_seed']), dev=dv)
    rig.env.close(); del rig; print(gi + 1, len(files), b, len(R['H']), int(np.sum(R['H'])), flush=True)
print('KP_DONE', len(glob.glob(f'{OD}/*.npz')))
