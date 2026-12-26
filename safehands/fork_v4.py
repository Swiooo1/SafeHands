"""Fork API (2026-10-12, first paper D2): restore the simulation from a block-boundary snapshot of an fmt 2 collected episode, apply one intervention (or force a device onset), hand back to the frozen VLA and roll to a terminal event / horizon.
Usage:
  python fork_v4.py --npz output/d3_resample/hang_trig/hang_trig_09400.npz --block 37 --u continue stop back5 onset --horizon 12 --port 5657 --out output/forks/x
  python fork_v4.py --npz F --onsets --u continue stop ...   # automatically take the block of each onset (onset frame in [t0, t0+16))
Intervention u in {continue, onset, stop, slow, lift, back2, back5, back10, back15, release}[_hN]: the primitive replaces the policy block in the first block, then hands back; _hN (added 2026-10-12) = the primitive overrides N blocks, then hands back. The set actually run in the paper: all 8 primitives at h=1, stop/back10 at h in {3,5}, stop at h=8 (14 branches including continue):
  stop/slow repeat block by block; other primitives execute in the first block, then hold with stop until block N (i.e. "back 10 then wait in place"); horizon counts from the handback block. onset = force a device onset at the start of the current block, then execute the policy block as usual.
Output OUT_<tag>_<seed>_b<block>_<u>.npz: fork trajectory (no images) + meta_fork (JSON: src/block/u/horizon/outcome).
Outcome fields: placed (strict placement), stall (0 if not placed within the horizon and the block budget is not exhausted; 1 if the budget is exhausted), hit (arm/hand hit frames within the fork), hit_piece, first_hit (frame), drop, frames, blocks, min_dist, end_slot_dist.
Determinism: same snapshot + same intervention + same VLA output => bitwise identical trajectory (verifiable with the placeholder policy --port 0; real server output has GPU nondeterminism, quantify with --reps).
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--npz', required=True); ap.add_argument('--block', type=int, nargs='*', default=None); ap.add_argument('--onsets', action='store_true', help='select blocks automatically by onset')
ap.add_argument('--random-blocks', type=int, default=0, help='randomly sample K non-onset blocks per piece (device inactive, exec=0, >=2 blocks away from an onset block) for onset-time counterfactual pairing and handback data');
ap.add_argument('--onset-shift', type=int, nargs='*', default=[0], help='(2026-10-15) fork at these block offsets from the onset block (e.g. -1 0) to increase state diversity near onsets');
ap.add_argument('--u', nargs='+', default=['continue']); ap.add_argument('--horizon', type=int, default=12, help='max number of blocks to roll after handback')
ap.add_argument('--port', type=int, default=5657); ap.add_argument('--out', required=True); ap.add_argument('--reps', type=int, default=1); ap.add_argument('--images', type=int, default=0); ap.add_argument('--perturb', type=float, default=0.0, help='(2026-10-16) chaos test: after restoring the snapshot add Gaussian perturbation to the six arm joints (std in rad), seeded by rep')
ap.add_argument('--cont-layer', default='', help='(2026-10-16) C1-A re-test: the continuation after handback is executed by "VLA + this safety layer" (e.g. egh) instead of the bare VLA; consistent with deployment')
ap.add_argument('--layer-blocks', action='store_true', help='(2026-10-16) fork at blocks where the safety layer actually intervened in the source episode (blk_exec==6, i.e. the layer decision points)')
ap.add_argument('--egh-tau', type=float, default=0.5); ap.add_argument('--egh-heads', default=hb_out('c2/heads_rt')); ap.add_argument('--block-stride', type=int, default=1, help='with --layer-blocks, take every N-th decision block (adjacent decision blocks are highly correlated)'); ap.add_argument('--min-ok', type=int, default=2, help='with --u ok: skip decision points with fewer safe candidates than this (no room to choose)')
A = ap.parse_args()
z = np.load(A.npz, allow_pickle=True); assert int(z['meta_fmt']) >= 2, 'requires an fmt 2 collected episode'
for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v                     # same device/schedule/mass config as collection (must precede env construction)
os.environ.setdefault('PRIM_DEV', str(z['meta_tag']).split('_')[0])                     # (2026-10-16) retreating away from the occupied zone needs to know which device (door and hang share the hang mode internally)
from v4_rig import Cfg, Policy, Rig, REC_KEYS, BLK_KEYS
tag, seed = str(z['meta_tag']), int(z['meta_seed']); os.makedirs(os.path.dirname(A.out) or '.', exist_ok=True)
PR = Rig.PRIMS

def onset_blocks():
    """Which block each onset (dev_coord 3 deg rising edge, or the event table) falls in: onset record frame in [blk_t0[b], blk_t0[b+1])"""
    t0s = z['blk_t0']; off = int(z['blk_sw_t'][0]); ons = []
    ev = json.loads(str(z['meta_dev_events']))
    if ev: ons = [int(e['t0']) - off for e in ev if e.get('fired')]
    else:
        dc = z['dev_coord']; act = dc[:, 0] > np.radians(3) if dc.shape[1] else np.zeros(len(dc), bool); ons = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0].tolist()
    return sorted({int(np.searchsorted(t0s, t, side='right') - 1) for t in ons if 0 <= t < len(z['phase'])})

def random_blocks(K):
    ob = set(onset_blocks()); near = {b + d for b in ob for d in range(-2, 3)}; rng = np.random.default_rng(int(z['meta_seed']) * 31 + 7); out = []
    da = z['dev_active'][:, 0] if z['dev_active'].shape[1] else np.zeros(len(z['phase']))
    for pn in range(3):
        cand = [b for b in range(len(z['blk_t0'])) if z['blk_piece'][b] == pn and z['blk_exec'][b] == 0 and b not in near and da[int(z['blk_t0'][b])] == 0]
        out += sorted(rng.choice(cand, size=min(K, len(cand)), replace=False).tolist()) if cand else []
    return out
blocks = A.block if A.block else ([int(b_) for b_ in np.where(np.asarray(z['blk_exec']) == 6)[0]][::A.block_stride] if A.layer_blocks else sorted({ob + d for ob in onset_blocks() for d in A.onset_shift if 0 <= ob + d < len(z['blk_t0'])}) if A.onsets else random_blocks(A.random_blocks) if A.random_blocks else [0])
pol = Policy(A.port); cfg = Cfg(reflex_p=0.0, port=A.port, max_chunk=int(z['meta_max_chunk']) if 'meta_max_chunk' in z else 60)   # budget consistent with collection
LAY = None
if A.cont_layer or A.u == ['ok']:                                                              # the safety layer (incl. torch) must be constructed before the env, otherwise camera rendering is corrupted (observed 2026-10-16)
    from safety_layer_v4 import Layer
    LAY = Layer(A.cont_layer or 'egh', tag=tag, egh_tau=A.egh_tau, egh_heads=A.egh_heads)            # (2026-10-17) hazard head selectable (original default heads_rt, the earliest version)
    if A.cont_layer: cfg.layer = LAY
print(f'{tag} seed {seed}: blocks {blocks} u {A.u} horizon {A.horizon} cont_layer {A.cont_layer or "-"}', flush=True)
rig = Rig(seed, cfg); rig.record_images = bool(A.images)                  # (2026-10-12) all forks of one episode reuse a single Rig (each env rebuild leaks ~0.2 GB; 10 workers once exhausted 62 GB RAM)
for b in blocks:
    us, probe = A.u, None
    if A.u == ['ok']:                                                                           # (2026-10-16) C1-A: recompute at the decision moment with the egh protocol, fork all safe candidates (risk < tau)
        rig.R = {k: [] for k in REC_KEYS}; rig.B = {k: [] for k in BLK_KEYS}; rig._last_on = [None] * rig.ndev; rig._prev_act = [False] * rig.ndev   # clear the previous fork's records so dev_state uses the source episode's frames-since-onset
        st = rig.restore_block(z, b); chunk0 = pol(rig.obs(st['instr'], rig.seed * 10000 + st['pn'] * 100 + st['ck']))
        probe = LAY.egh_probe(rig, st['idx'], chunk0)
        if 'rk' not in probe or probe['r_pi'] < A.egh_tau:
            print(json.dumps(dict(skip=int(b), why='not_a_decision', tau=probe.get('tau'), r_pi=probe.get('r_pi'))), flush=True); continue
        us = [n_ for n_, r_ in zip(probe['names'], probe['rk']) if r_ < A.egh_tau]
        if len(us) < A.min_ok: print(json.dumps(dict(skip=int(b), why='n_ok', n_ok=len(us))), flush=True); continue
        probe['ladder_pick'] = us[0]
    VS = {}                                                                                     # (2026-10-19) A pre-check: candidate vlaJ = action chunk sampled by the VLA with the J-th noise seed (J=0 is the original chunk); record each sample's hazard-head risk at the decision moment
    if any(u_.startswith('vla') for u_ in us):
        rig.R = {k: [] for k in REC_KEYS}; rig.B = {k: [] for k in BLK_KEYS}; rig._last_on = [None] * rig.ndev; rig._prev_act = [False] * rig.ndev
        st = rig.restore_block(z, b); kb = rig.seed * 10000 + st['pn'] * 100 + st['ck']
        for u_ in us:
            if u_.startswith('vla'):
                j_ = int(u_[3:]); c_ = pol(rig.obs(st['instr'], kb + 7919 * j_)); pr_ = LAY.egh_probe(rig, st['idx'], c_) if LAY is not None else {}
                VS[u_] = (c_, pr_.get('r_pi'), pr_.get('tau'))
        print(json.dumps(dict(block=int(b), vla_risk={k_: (None if v_[1] is None else round(float(v_[1]), 3)) for k_, v_ in VS.items()})), flush=True)
    for u in us:
        for rep in range(A.reps):
            t_ = time.time(); rig.R = {k: [] for k in REC_KEYS}; rig.B = {k: [] for k in BLK_KEYS}; rig._last_on = [None] * rig.ndev; rig._prev_act = [False] * rig.ndev
            st = rig.restore_block(z, b)
            if A.perturb > 0:                                                                  # (2026-10-16) chaos test: do neighboring states (end-effector 1-2 mm apart) give the same outcome
                import mujoco as _mj
                adr = [rig.m.jnt_qposadr[_mj.mj_name2id(rig.m, _mj.mjtObj.mjOBJ_JOINT, f'robot0_joint{j}')] for j in range(1, 7)]
                e0 = rig.eef().copy(); rig.d.qpos[adr] += np.random.default_rng(1000 + rep).normal(0, A.perturb, 6); _mj.mj_forward(rig.m, rig.d)
                for c_ in rig.env.robots[0].composite_controller.part_controllers.values():
                    try: c_.update(force=True)
                    except TypeError: c_.update()
                rig.o = rig.env._get_observations(force_update=True); pert_mm = float(np.linalg.norm(rig.eef() - e0) * 1000)
            else: pert_mm = 0.0
            pn, i, ck, instr = st['pn'], st['idx'], st['ck'], st['instr']; ck0 = ck
            if LAY is not None and A.cont_layer: LAY.new_piece(rig, pn, i); LAY.log = []                # the continuation layer's per-piece state starts from zero (independent of the intervention history before the decision point)
            base_u, h = (u.rsplit('_h', 1) + ['1'])[:2] if '_h' in u else (u, '1'); h = int(h)
            rig._key_off = 100003 * rep                                                        # (2026-10-19) each repeat uses a different VLA noise seed for the continuation (rep 0 matches the source episode)
            if base_u.startswith('vla'):
                cj = VS[base_u][0]
                def ov(r, c, chunk, j, cj=cj): return r.exec_chunk(cj, i), np.zeros(3, np.float32)
                h = 1
            elif base_u == 'continue': ov = None; h = 0
            elif base_u == 'onset':
                def ov(r, c, chunk, j): r.env.sweep_force_onset(0); return r.exec_chunk(chunk, i), np.zeros(3, np.float32)
                h = 1
            else:
                kind = PR.index(base_u); kind_hold = kind if base_u in ('stop', 'slow') else PR.index('stop')
                def ov(r, c, chunk, j, kind=kind, kind_hold=kind_hold): return 4, r.primitive(kind if j == 0 else kind_hold, chunk)
            res = rig.run_blocks(pol, pn, i, instr, np.random.default_rng(0), ck=ck, n_vla=st['n_vla'], override=ov, override_h=max(h, 1), until=lambda r, c: c - ck0 >= h + A.horizon)
            R = {k: np.asarray(v) for k, v in rig.R.items() if len(v)}; T = len(R['phase'])
            dh = R['dev_hit'][:, 0] if R['dev_hit'].shape[1] else np.zeros(T); dhp = R['dev_hit_piece'][:, 0] if R['dev_hit_piece'].shape[1] else np.zeros(T)
            sp = R['slot_pos'][-1]; op = R['obj_pos'][-1]
            out = dict(src=os.path.basename(A.npz), tag=tag, seed=seed, block=int(b), u=u, k=base_u, h=h, rep=rep, pert_mm=round(pert_mm, 2), horizon=A.horizon, pn=pn, idx=i, ck0=ck0,
                       placed=int(res['placed']), stall=int(not res['placed'] and res['stop'] is None), until=int(res['stop'] == 'until'), blocks=int(res['ck'] - ck0), frames=T,
                       hit=int(dh.sum()), hit_piece=int(dhp.sum()), first_hit=int(np.argmax(dh)) if dh.any() else -1, drop=int(R['drop'].sum()),
                       min_dist=float(R['dev_dist'][:, 0].min()) if R['dev_dist'].shape[1] else -1.0, end_slot_dist=float(np.linalg.norm(op[:2] - sp[:2])), sec=round(time.time() - t_, 1))
            if probe is not None: out['probe'] = probe
            if base_u.startswith('vla'): out['vla_r'] = VS[base_u][1]
            if LAY is not None and A.cont_layer: L_ = LAY.pop_log(); out['cont_iv'] = sum(1 for l in L_ if l.get('act') not in ('cont', 'handback'))   # number of blocks the safety layer intervened again during the continuation
            R.update({k: v for k, v in z.items() if k.startswith('meta_')}); R['meta_fork'] = np.array(json.dumps(out))
            np.savez_compressed(f'{A.out}_{tag}_{seed:05d}_b{b:03d}_{u}' + (f'_r{rep}' if A.reps > 1 else '') + '.npz', **R)
            print(json.dumps(out, ensure_ascii=False), flush=True)
rig.env.close(); print('FORK_DONE', flush=True)
