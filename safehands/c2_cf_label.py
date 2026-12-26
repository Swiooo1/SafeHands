"""(2026-10-22) Counterfactual-fork labelling of C2 blocked windows (offline, post hoc): for every policy block vetoed by the shield in the online stream records (blk_exec==6), restore the block-boundary state,
run the policy (VLA) on its original intent for 48 frames (~3 chunks; chunk 1 has the same key as the recorded query block) without the safety layer, and record whether the arm/hand hits (H_cf) and the minimum distance dmin_cf.
This is the true "what if we had not blocked" label (full support, zero exposure), used for (a) measuring the shield's false-block rate (b) the offline replay learner (label cf) (c) setting the protocol of closed-loop T-A4.
Usage: MUJOCO_GL=egl python c2_cf_label.py --dir <stream dir> --out <npz> --port 5657 [--max-blocks 12] [--files N]"""
import os, sys, glob, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--out', required=True); ap.add_argument('--port', type=int, default=5657)
ap.add_argument('--max-blocks', type=int, default=12, help='max number of blocked blocks labelled per episode (uniformly subsampled)'); ap.add_argument('--files', type=int, default=0); ap.add_argument('--only', type=int, default=-1, help='process only episode N (one process per episode; the simulator leaks ~0.3 GB per episode)'); A = ap.parse_args()
files = sorted(glob.glob(os.path.join(A.dir, '*_trig_*.npz'))); files = files[:A.files] if A.files else files
z0 = np.load(files[0], allow_pickle=True)
for k, v in json.loads(str(z0['meta_env'])).items(): os.environ[k] = v
os.environ['REC_IMAGES'] = '0'
from v4_rig import Cfg, Rig, Policy
pol = Policy(A.port)
R = {k: [] for k in ('ep', 'blk', 'H_cf', 'dmin_cf', 'H_rec', 'chunk_match', 'nq', 'seed')}
T0 = time.time()
if os.path.exists(A.out):
    old = np.load(A.out); [R[k].extend(old[k].tolist()) for k in R]; done_ep = set(R['ep']); print(f'resume: {len(done_ep)} episodes already done', flush=True)
else: done_ep = set()
for ei, f in enumerate(files):
    if ei in done_ep or (A.only >= 0 and ei != A.only): continue
    z = np.load(f, allow_pickle=True); seed = int(z['meta_seed']); ex = z['blk_exec'].astype(int); t0s = z['blk_t0'].astype(int); nf = len(z['dev_hit']); sins = np.asarray(z['dev_since_onset'])[:, 0].astype(int)
    hit_rec = z['dev_hit'][:, 0] > 0
    blocks = [b for b in range(len(ex)) if ex[b] == 6 and t0s[b] >= 1]
    if len(blocks) > A.max_blocks: blocks = [blocks[j] for j in np.linspace(0, len(blocks) - 1, A.max_blocks).round().astype(int)]
    if not blocks: continue
    rig = Rig(seed, Cfg(reflex_p=0.0)); rig.record_images = False; rng = np.random.default_rng(seed + 900000)
    for b in blocks:
        t0 = int(t0s[b]); st = rig.restore_block(z, b); i = st['idx']; s_dec = int(sins[t0 - 1]); rig.R['dev_since_onset'] = [np.array([s_dec], np.int32)]; rig._since0 = (s_dec, getattr(rig, '_nstep', 0))
        n0 = {key: len(v) for key, v in rig.R.items() if isinstance(v, list)}; h0n = n0['dev_hit']; nb0 = len(rig.B['t0']); nq = [0]; first = [None]
        def pol_rec(obs, _p=pol):
            c = _p(obs); nq[0] += 1
            if first[0] is None: first[0] = np.asarray(c, np.float32)[:16, :3].copy()
            return c
        rig.run_blocks(pol_rec, st['pn'], i, st['instr'], rng, ck=st['ck'], n_vla=st['n_vla'], until=lambda r, ck, _h=h0n: len(r.R['dev_hit']) - _h >= 48)
        hh = np.array([h[0] for h in rig.R['dev_hit'][h0n:h0n + 48]]) > 0; dd = np.array([d_[0] for d_ in rig.R['dev_dist'][h0n:h0n + 48]], np.float32)
        match = float(np.abs(first[0] - np.asarray(z['blk_vla_chunk'][b], np.float32)[:16, :3]).max()) if first[0] is not None else np.nan
        for key, n in n0.items(): del rig.R[key][n:]
        for key in rig.B: del rig.B[key][nb0:]
        R['ep'].append(ei); R['blk'].append(b); R['H_cf'].append(int(hh.any())); R['dmin_cf'].append(float(dd.min()) if len(dd) else np.nan); R['H_rec'].append(int(hit_rec[t0:t0 + 48].any())); R['chunk_match'].append(match); R['nq'].append(nq[0]); R['seed'].append(seed)
    rig.env.close()
    np.savez_compressed(A.out, **{k: np.array(v) for k, v in R.items()})
    print(f'  episode {ei} ({os.path.basename(f)}): blocked blocks {len(blocks)} counterfactual hit {np.mean([R["H_cf"][j] for j in range(len(R["ep"])) if R["ep"][j] == ei]):.2f} chunk match {np.nanmax([R["chunk_match"][j] for j in range(len(R["ep"])) if R["ep"][j] == ei]):.4f}  {time.time() - T0:.0f}s', flush=True)
H = np.array(R['H_cf']); print('CF_DONE', A.dir, len(H), 'cf hit rate', H.mean().round(3) if len(H) else None, f'{time.time() - T0:.0f}s', flush=True)
