"""(2026-10-17) Primitive samples for the hazard head (third version, replaces the fork labels of c1_primdata). Source episodes = output/e2_egh/egh (seeds 9600-9611, disjoint from the closed-loop re-test seeds 9612-9635);
take the decision chunks where the shield actually intervened, restore the state, and for each candidate primitive:
  path = lay._egh_target (same function as the closed-loop shield: back direction away_h + tracking model + stuck feedback; the stuck-direction table is rebuilt chunk by chunk from this piece's earlier commanded/actual displacements with the same closed-loop rule _fb_rule);
  exposure = computed against the 400-frame occupancy memory; zeta = (frames since onset/200, swung out?), frames since onset taken from the last frame recorded at decision time (t0-1), same convention as the closed-loop shield reading
         (restore_block's own _since0 uses t0, 1 frame late; overridden here);
  label = actually execute the primitive in simulation (v4_rig.primitive, same function as the closed-loop executor) then hold the final target; H = arm/hand hit within 48 frames of the decision point; H_own = hit during the primitive's own execution.
Real consequences of not reaching, getting stuck or lagging all enter the label; consistent with the exposure model's 'hold after finishing the path' assumption; no dependence on the old shield's continuation.
Usage: MUJOCO_GL=egl python c1_primsim.py --cell door_dwell [--max-blocks 20] [--files N] [--out output/c1_fix2/primsim_door_dwell.npz]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, glob, argparse, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--cell', required=True); ap.add_argument('--src', default=hb_out('e2_egh/egh'))
ap.add_argument('--occ', default=hb_out('c2/occ_memory_t400.npz')); ap.add_argument('--max-blocks', type=int, default=20)
ap.add_argument('--files', type=int, default=0); ap.add_argument('--out', default='')
A = ap.parse_args(); out = A.out or hb_out(f'c1_fix2/primsim_{A.cell}.npz')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
files = sorted(glob.glob(f'{A.src}/{A.cell}/*.npz'))[:A.files or None]
envs = {json.dumps(json.loads(str(np.load(f, allow_pickle=True)['meta_env'])), sort_keys=True) for f in files}
assert len(envs) == 1, f'{A.cell}: inconsistent scene config across source episodes {len(envs)}'
for k, v in json.loads(envs.pop()).items(): os.environ[k] = v
dv = A.cell.split('_')[0]
os.environ.update(PRIM_GRIP='chunk', PRIM_SMOOTH='1', PRIM_BACK='away_h', PRIM_DEV=dv, PRIM_OCC=A.occ)
from v4_rig import Rig, Cfg
from safety_layer_v4 import Layer, LADDER
from c2_expo import keypoints, exposure, load_memory
MEM, TB = load_memory(A.occ); mem = MEM.get(dv, {})
NAMES = [k for k in LADDER if k != 'release']
R = {k: [] for k in ('e', 'zeta', 'H', 'H_own', 'h0', 'seed', 'dev', 'src', 'block', 'u', 'nb', 'blocked', 'realized', 'tau')}
T0 = time.time()

def set_since(rig, s):                                                                        # frames since onset at decision time, same convention as the closed-loop shield reading
    rig.R['dev_since_onset'] = [np.array([s], np.int32)]; rig._since0 = (s, getattr(rig, '_nstep', 0))

for f in files:
    z = np.load(f, allow_pickle=True); L = json.loads(str(z['meta_layer_log'])); seed = int(z['meta_seed'])
    t0s = z['blk_t0'].astype(int); ex = z['blk_exec'].astype(int); cmd = z['action'][:, :3].astype(float); pos = z['eef_pos'].astype(float); bp = z['blk_piece'].astype(int)
    sins = np.asarray(z['dev_since_onset'])[:, 0].astype(int)
    blocks = [b for b, e in enumerate(L) if e.get('phase') == 'egh' and b + 1 < len(t0s) and t0s[b] >= 1]
    if len(blocks) > A.max_blocks: blocks = [blocks[j] for j in np.linspace(0, len(blocks) - 1, A.max_blocks).round().astype(int)]
    if not blocks: continue
    rig = Rig(seed, Cfg(reflex_p=0.0)); rig.record_images = False; Rig._OCC = None
    lay = Layer('egh', tag=A.cell, egh_heads=hb_out('c2/heads_rt400p'))
    for b in blocks:
        dirs = []; j0 = b                                                                     # rebuild the stuck-direction table (this piece's earlier chunks, same rule as closed loop)
        while j0 - 1 >= 0 and bp[j0 - 1] == bp[b]: j0 -= 1
        for j in range(j0, b):
            s_, e_ = t0s[j], t0s[j + 1]
            if s_ < 1: continue
            kind = L[j].get('k', 'policy') if (ex[j] == 6 and L[j].get('phase') == 'egh') else 'policy'
            dirs = Layer._fb_rule(dirs, kind, cmd[e_ - 1] - pos[s_ - 1], pos[e_ - 1] - pos[s_ - 1])
        t0 = t0s[b]; s_dec = int(sins[t0 - 1])
        st = rig.restore_block(z, b); i = st['idx']; set_since(rig, s_dec)
        ds = lay.dev_state(rig); tau = int(ds['since']); act = float(ds['active']); lay._blk_dirs = dirs
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef().copy()
        chunk = np.asarray(z['blk_vla_chunk'][b], np.float32); c = chunk[:16, :3]
        PRE = {}                                                                              # compute every candidate's path/exposure once at the decision moment (the away direction depends on frames since onset; after executing one candidate the sim state has advanced and it cannot be recomputed)
        for k in NAMES:
            path = lay._egh_target(rig, eef0, k, c); e, _ = exposure(kp0, eef0, path, tau, mem, None, TB)
            PRE[k] = (e, bool(dirs) and k in Layer.MOVING and float(np.abs(path - eef0[None]).max()) < 1e-7, lay._egh_cmd_path(rig, eef0, k, c)[-1] - eef0)
        for k in NAMES:
            e, blocked, dcmd = PRE[k]
            rig.restore_block(z, b); set_since(rig, s_dec)
            n0 = {key: len(v) for key, v in rig.R.items() if isinstance(v, list)}; h0n = n0['dev_hit']; cmds = []; orig = rig.exec15
            def rec(a15, phase=0, _o=orig): cmds.append(np.asarray(a15, np.float32).copy()); return _o(a15, phase)
            rig.exec15 = rec
            try: rig.primitive(Rig.PRIMS.index(k), chunk, 4)
            finally: rig.exec15 = orig
            n_own = len(rig.R['dev_hit']) - h0n; e_own = rig.eef().copy()
            while len(rig.R['dev_hit']) - h0n < 48: rig.exec15(cmds[-1], 4)
            hh = np.array([h[0] for h in rig.R['dev_hit'][h0n:h0n + 48]]) > 0
            nd = float(np.linalg.norm(dcmd)); realized = float((e_own - eef0) @ (dcmd / nd) / nd) if nd > 0.005 else np.nan
            for key, n in n0.items(): del rig.R[key][n:]                                      # discard this candidate's per-frame records (save memory)
            R['e'].append(e); R['zeta'].append(np.array([tau / 200., act], np.float32)); R['H'].append(int(hh.any())); R['H_own'].append(int(hh[:n_own].any())); R['h0'].append(int(hh[0]))
            R['seed'].append(seed); R['dev'].append(dv); R['src'].append(os.path.basename(f)); R['block'].append(b); R['u'].append(k); R['nb'].append(len(dirs)); R['blocked'].append(int(blocked))
            R['realized'].append(realized); R['tau'].append(tau)
    print(f'  {os.path.basename(f)}: {len(blocks)} points, samples {len(R["H"])}, {time.time() - T0:.0f}s', flush=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, **{k: np.array(v) for k, v in R.items()})
H = np.array(R['H']); print('PRIMSIM_DONE', A.cell, len(H), 'hit rate', H.mean().round(3) if len(H) else None, 'blocked', int(np.sum(R['blocked'])), f'{time.time() - T0:.0f}s')
