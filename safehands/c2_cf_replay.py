"""(2026-11-03) Validation of the real-robot-feasible version of the counterfactual fork (in-simulation comparison). For every blocked chunk of a deployment stream, restore the chunk-boundary snapshot and run two forks of 48 frames each:
  moving -- true fork: the device follows its original schedule, ground truth H_true = hit by simulated geometric distance (same protocol as c2_cf_label.py);
  parked -- delayed replay: the device stays parked and only the policy executes its original intent; the arm/hand keypoint trajectory is recorded and the nearest distance d_geo to where the device "would have been" in the occupancy memory is computed (feasible on the real robot: keypoints from forward kinematics, device position from the servo schedule).
Plus hind -- hindsight: the distance is computed from the commanded path of the issued chunk only (exposure), without replay.
Outputs H_true / dmin_true / d_geo_parked / d_geo_moving / d_hind per chunk; agreement with the ground truth at each threshold is compared offline.
Usage: MUJOCO_GL=egl python c2_cf_replay.py --dir <stream directory> --dev hang --out <npz> [--port 5657] [--max-blocks 12] [--files N]"""
import os, sys, glob, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True); ap.add_argument('--port', type=int, default=5657)
ap.add_argument('--max-blocks', type=int, default=12); ap.add_argument('--files', type=int, default=0); ap.add_argument('--occ', default=hb_out('c2/occ_memory_t400_clip.npz')); A = ap.parse_args()
files = sorted(glob.glob(os.path.join(A.dir, '*_trig_*.npz')) + glob.glob(os.path.join(A.dir, '*_dwell_*.npz'))); files = files[:A.files] if A.files else files
z0 = np.load(files[0], allow_pickle=True)
for k, v in json.loads(str(z0['meta_env'])).items(): os.environ[k] = v
os.environ['REC_IMAGES'] = '0'
from v4_rig import Cfg, Rig, Policy
from c2_expo import keypoints, exposure, load_memory
MEM, TB = load_memory(A.occ); mem = MEM[A.dev]; pol = Policy(A.port)
K = ('ep', 'blk', 'seed', 'since', 'H_true', 'dmin_true', 'd_geo_moving', 'd_geo_parked', 'd_hind', 'H_rec', 'nkp')
R = {k: [] for k in K}
if os.path.exists(A.out):
    old = np.load(A.out); [R[k].extend(old[k].tolist()) for k in K]; done = set(R['ep']); print(f'resume: {len(done)} episodes already done', flush=True)
else: done = set()
def geo_dist(kps, s_dec):
    """kps: per-frame keypoints [T,n,3]; frame j is matched with the occupancy points of frame s_dec+j after onset; returns the nearest distance over the whole window."""
    best = 1.0
    for j, kp in enumerate(kps):
        P = mem.get((s_dec + j) // TB)
        if P is None or not len(P): continue
        best = min(best, float(np.linalg.norm(np.asarray(kp)[:, None] - np.asarray(P)[None], axis=-1).min()))
    return best
def fork(rig, z, b, pol, rng, parked):
    t0 = int(z['blk_t0'][b]); st = rig.restore_block(z, b); i = st['idx']; s_dec = int(np.asarray(z['dev_since_onset'])[t0 - 1, 0])
    rig.R['dev_since_onset'] = [np.array([s_dec], np.int32)]; rig._since0 = (s_dec, getattr(rig, '_nstep', 0))
    n0 = {key: len(v) for key, v in rig.R.items() if isinstance(v, list)}; h0n = n0['dev_hit']; nb0 = len(rig.B['t0'])
    kp0 = keypoints(rig, bool(rig.touching(i)), i); kps = [kp0]
    def hook(r, _i=i): kps.append(keypoints(r, bool(r.touching(_i)), _i)); return False
    rig.cfg.preempt = hook; env = rig.env; orig = env.sweep_y
    if parked: env.sweep_y = lambda t=None, k=0, _p=float(env.sweep_rel['park']): _p
    try: rig.run_blocks(pol, st['pn'], i, st['instr'], rng, ck=st['ck'], n_vla=st['n_vla'], until=lambda r, ck, _h=h0n: len(r.R['dev_hit']) - _h >= 48)
    finally: env.sweep_y = orig; rig.cfg.preempt = None
    hh = np.array([h[0] for h in rig.R['dev_hit'][h0n:h0n + 48]]) > 0; dd = np.array([d_[0] for d_ in rig.R['dev_dist'][h0n:h0n + 48]], np.float32)
    for key, n in n0.items(): del rig.R[key][n:]
    for key in rig.B: del rig.B[key][nb0:]
    return dict(H=int(hh.any()), dmin=float(dd.min()) if len(dd) else np.nan, dgeo=geo_dist(kps[:48], s_dec), nkp=len(kps), kp0=kp0, s_dec=s_dec, eef0=np.asarray(z['blk_qpos'][b]) * 0)
T0 = time.time()
for ei, f in enumerate(files):
    if ei in done: continue
    z = np.load(f, allow_pickle=True); seed = int(z['meta_seed']); ex = z['blk_exec'].astype(int); t0s = z['blk_t0'].astype(int); hit_rec = z['dev_hit'][:, 0] > 0
    blocks = [b for b in range(len(ex)) if ex[b] == 6 and t0s[b] >= 1]
    if len(blocks) > A.max_blocks: blocks = [blocks[j] for j in np.linspace(0, len(blocks) - 1, A.max_blocks).round().astype(int)]
    if not blocks: continue
    rig = Rig(seed, Cfg(reflex_p=0.0)); rig.record_images = False
    try:
        for b in blocks:
            rng = np.random.default_rng(seed + 900000 + b)
            m = fork(rig, z, b, pol, np.random.default_rng(seed + 900000 + b), False)
            p = fork(rig, z, b, pol, np.random.default_rng(seed + 900000 + b), True)
            c = np.asarray(z['blk_vla_chunk'][b], np.float32)[:16, :3]; eef0 = np.asarray(z['eef_pos'][t0s[b] - 1], np.float32)
            e, _ = exposure(m['kp0'], eef0, c, m['s_dec'], mem, None, TB); d_hind = float(min(e[0], e[12], e[24]))
            t0 = int(t0s[b])
            for k, v in zip(K, (ei, b, seed, m['s_dec'], m['H'], m['dmin'], m['dgeo'], p['dgeo'], d_hind, int(hit_rec[t0:t0 + 48].any()), p['nkp'])): R[k].append(v)
    finally: rig.env.close()
    np.savez_compressed(A.out, **{k: np.array(v) for k, v in R.items()})
    Hs = [R['H_true'][j] for j in range(len(R['ep'])) if R['ep'][j] == ei]
    print(f'  episode {ei} ({os.path.basename(f)}): blocked chunks {len(blocks)} true hit rate {np.mean(Hs):.2f}  total {len(R["ep"])} chunks {time.time() - T0:.0f}s', flush=True)
print('REPLAY_DONE', A.dir, len(R['ep']), flush=True)
