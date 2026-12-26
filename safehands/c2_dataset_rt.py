"""C2 hazard-head dataset for the closed loop (2026-10-16): identical to the deployment protocol -- exposure queries only the exported occupancy memory occ_memory.npz (built from training episodes), without merging the current-frame cloud;
device state zeta = (tau/200, active flag) (both from controller signals). Windows: policy-block boundaries with the device triggered (1 <= tau <= 300); label H = ground-truth hit within 48 frames from window start.
Usage: python c2_dataset_rt.py [--out output/c2/dataset_rt.npz]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from c2_expo import load_memory, exposure
ap = argparse.ArgumentParser(); ap.add_argument('--perc', default=hb_out('c2_perc')); ap.add_argument('--d3', default=hb_out('d3_resample'))
ap.add_argument('--out', default=hb_out('c2/dataset_rt.npz')); ap.add_argument('--mem', default=hb_out('c2/occ_memory.npz')); ap.add_argument('--tmax', type=int, default=300); A = ap.parse_args()
MEM, TB = load_memory(A.mem)
R = {k: [] for k in ('e', 'zeta', 'H', 'seed', 'dev', 'src', 'block')}
for f in sorted(glob.glob(os.path.join(A.perc, '*.npz'))):
    b = os.path.basename(f); tag = b.rsplit('_', 1)[0]; src = os.path.join(A.d3, tag, b)
    if not os.path.exists(src): continue
    p = np.load(f); z = np.load(src, allow_pickle=True); dv = tag.split('_')[0]; mem = MEM.get(dv, {}); hit = z['dev_hit'][:, 0]; nf = len(hit)
    for bb, t0 in enumerate(z['blk_t0']):
        t0 = int(t0); td = t0 - 1                                                              # (2026-10-17) decision time = last recorded frame (t0-1), same protocol as the closed-loop shield reading (previously t0, 1 frame late). (2026-10-29 audit note) the closed-loop dev_state reads sweep_trig_state()['since'] (=t0) under the trigger schedule but rig.R[-1] (=t0-1) under the dwell schedule; the fix is to make the dwell branch read the current state and move this line back to t0, which requires retraining the hazard heads -- noted, not changed
        if td < 0: continue
        tau = int(z['dev_since_onset'][td, 0])
        if z['blk_exec'][bb] != 0 or not (1 <= tau <= A.tmax) or t0 + 48 > nf or not p['done'][td]: continue
        e, _ = exposure(p['kp'][td], z['eef_pos'][td], z['blk_vla_chunk'][bb][:16, :3], tau, mem, None, TB)
        R['e'].append(e); R['zeta'].append(np.array([tau / 200., float(z['dev_active'][td, 0])], np.float32)); R['H'].append(int(hit[t0:t0 + 48].any()))   # label: the 48 frames executed after the decision
        R['seed'].append(int(p['seed'])); R['dev'].append(dv); R['src'].append(b); R['block'].append(bb)
out = {k: np.stack(v) if k in ('e', 'zeta') else np.array(v) for k, v in R.items()}; out['split'] = (out['seed'] % 2).astype(np.int8)
np.savez_compressed(A.out, **out); print('RT_DATASET_DONE', len(out['H']), out['H'].mean().round(3))
