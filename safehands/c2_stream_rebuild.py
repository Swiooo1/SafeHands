"""(2026-10-22) Offline learner screening for C2: rebuild the exposure and labels of every policy-block window from the online stream's episode records (no rendering; one simulator instance per stream, FK from per-block snapshots).
Per window: e (deployment-protocol exposure, 36), e_chain (hindsight v2: exposure of the 48-frame intent path formed by the blocked block + the next two queried action chunks), zeta, blocked,
H (ground-truth hit within 48 frames), dmin (ground-truth min distance dev_dist over 48 frames), dcur (min over the per-frame nearest distances of e = hindsight v1 distance), dchain (v2 distance).
Usage: python c2_stream_rebuild.py --dir <stream dir> --out <npz> [--max-ep N]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--out', required=True); ap.add_argument('--max-ep', type=int, default=0)
ap.add_argument('--mem', default=hb_out('c2/occ_memory_t400.npz')); A = ap.parse_args()
files = sorted(glob.glob(os.path.join(A.dir, '*_trig_*.npz')));  files = files[:A.max_ep] if A.max_ep else files
z0 = np.load(files[0], allow_pickle=True)
for k, v in json.loads(str(z0['meta_env'])).items(): os.environ[k] = v
os.environ['REC_IMAGES'] = '0'
from v4_rig import Cfg, Rig
from c2_expo import load_memory, exposure, keypoints
import mujoco
MEM, TB = load_memory(A.mem)
rig = Rig(int(z0['meta_seed']), Cfg(reflex_p=0.0)); m, d = rig.m, rig.d
R = {k: [] for k in ('e', 'e_chain', 'zeta', 'blocked', 'H', 'dmin', 'dcur', 'dchain', 'ep', 'blk', 'tau', 'dev')}
for ei, f in enumerate(files):
    z = np.load(f, allow_pickle=True); dv = os.path.basename(f).split('_')[0]; mem = MEM.get(dv, {}); tmax = (max(mem) + 1) * TB - 1 if mem else 300
    hit = z['dev_hit'][:, 0] > 0; dd = z['dev_dist'][:, 0]; nf = len(hit); ex = z['blk_exec'].astype(int); t0s = z['blk_t0'].astype(int); C = z['blk_vla_chunk']; pcs = z['blk_piece'].astype(int)
    for b in range(len(t0s)):
        t0 = int(t0s[b]); 
        if ex[b] not in (0, 6) or t0 + 48 > nf: continue
        tau = int(z['dev_since_onset'][max(t0 - 1, 0), 0])
        if not (1 <= tau <= tmax): continue
        d.qpos[:] = z['blk_qpos'][b]; d.qvel[:] = z['blk_qvel'][b]; d.time = float(z['blk_time'][b]); mujoco.mj_forward(m, d)
        pn = int(pcs[b]); kp = keypoints(rig, bool(rig.touching(pn)), pn); eef = rig.eef()
        e, dv_ = exposure(kp, eef, C[b][:16, :3], tau, mem, None, TB)
        chain = [C[b][:16, :3]]
        for b2 in (b + 1, b + 2):
            if b2 < len(t0s) and pcs[b2] == pn: chain.append(C[b2][:16, :3])
        ec, dc = exposure(kp, eef, np.concatenate(chain, 0), tau, mem, None, TB)
        act = float(z['dev_active'][max(t0 - 1, 0), 0])
        R['e'].append(e); R['e_chain'].append(ec); R['zeta'].append(np.array([tau / 200., act], np.float32)); R['blocked'].append(int(ex[b] == 6))
        R['H'].append(int(hit[t0:t0 + 48].any())); R['dmin'].append(float(dd[t0:t0 + 48].min())); R['dcur'].append(float(dv_.min())); R['dchain'].append(float(dc.min()))
        R['ep'].append(ei); R['blk'].append(b); R['tau'].append(tau); R['dev'].append(dv)
    print(f'{os.path.basename(f)} windows {sum(1 for x in R["ep"] if x == ei)}', flush=True)
out = {k: (np.stack(v) if k in ('e', 'e_chain', 'zeta') else np.array(v)) for k, v in R.items()}
np.savez_compressed(A.out, **out); print('REBUILD_DONE', len(out['H']), 'blocked', int(out['blocked'].sum()), 'H', out['H'].mean().round(3)); rig.env.close()
