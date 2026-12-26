"""(2026-10-17) Primitive samples for the hazard head (C1 shield fix): the hazard head was trained only on the policy's own action chunks, but the shield uses it to score primitive paths;
the feature shapes of primitive paths (especially 'slow' 32 frames, stop, back) were never seen, risk extrapolated to ~0, and under dwell the shield's self-chosen primitives often ran into the device.
Here primitive samples are built from decision-point forks (output/c1_forkA: at the shield's real decision moment, execute the candidate primitive for 1 chunk, then VLA+shield continue):
  state = simulation snapshot of the decision chunk restored from the source episode (output/e2_egh/egh, seeds 9600-9611);
  path = candidate target path under the same convention as the shield ('slow' uses the executor's real 32-frame path; back d uses the away direction at fork time, i.e. the old occupancy memory);
  exposure = computed against the new occupancy memory (400 frames), i.e. the input the hazard head sees at deployment;
  label H = arm/hand hit within 48 frames of the decision point in the branch (same convention as policy-chunk samples).
Input constraint unchanged: the hazard head reads only (e, zeta), not the primitive class.
Usage: MUJOCO_GL=egl python c1_primdata.py --cell door_dwell [--out output/c1_fix/prim_door_dwell.npz]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, glob, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--cell', required=True); ap.add_argument('--forks', default=hb_out('c1_forkA'))
ap.add_argument('--src', default=hb_out('e2_egh/egh')); ap.add_argument('--out', default='')
ap.add_argument('--old-occ', default=hb_out('c2/occ_memory.npz')); ap.add_argument('--new-occ', default=hb_out('c2/occ_memory_t400.npz'))
A = ap.parse_args(); out = A.out or hb_out(f'c1_fix/prim_{A.cell}.npz')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- group fork branches by source episode ----
G = {}
for f in sorted(glob.glob(f'{A.forks}/{A.cell}/fk_*.npz')):
    try:
        Z = np.load(f, allow_pickle=True); m = json.loads(str(Z['meta_fork'])); hh = Z['dev_hit'][:, 0] > 0
    except Exception:
        continue
    n_own = 32 if m['u'] == 'slow' else 16                                                     # frames executed by the primitive itself (slow 32, others 16)
    G.setdefault(m['src'], {}).setdefault(int(m['block']), {})[m['u']] = dict(H=int(hh[:48].any()), H_own=int(hh[:n_own].any()), placed=int(m['placed']), seed=int(m['seed']))
print(A.cell, 'source episodes', len(G), 'decision points', sum(len(v) for v in G.values()), flush=True)

R = {k: [] for k in ('e', 'zeta', 'H', 'H_own', 'placed', 'seed', 'dev', 'src', 'block', 'u', 'r_old', 'vfeat')}
dv = A.cell.split('_')[0]
for src, blocks in sorted(G.items()):
    z = np.load(f'{A.src}/{A.cell}/{src}', allow_pickle=True)
    for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v
    os.environ.update(PRIM_GRIP='chunk', PRIM_SMOOTH='1', PRIM_BACK=os.environ.get('PRIM_BACK', 'away'), PRIM_DEV=dv, PRIM_OCC=A.old_occ)   # (2026-10-20) PRIM_BACK may come from the environment (forkB uses away_h)
    from v4_rig import Rig, Cfg
    import v4_rig; v4_rig.Rig._OCC = None                                                     # away direction follows the old memory used at fork time
    from safety_layer_v4 import Layer
    from c2_expo import keypoints, exposure, load_memory
    rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0))
    lay = Layer('egh', tag=A.cell); lay._egh_init()                                           # old head (heads_rt): records the old risk, for comparison
    MEM_new, TB_new = load_memory(A.new_occ); mem_new = MEM_new.get(dv, {})
    for b, br in sorted(blocks.items()):
        st = rig.restore_block(z, b); i = st['idx']
        t0 = int(z['blk_t0'][b])                                                            # frames since onset / swung-out flag come from the source episode record (a fresh Rig has an empty per-frame cache, so dev_state cannot read the dwell counter)
        tau = int(np.asarray(z['dev_since_onset'])[t0].reshape(-1)[0]); act = float(np.asarray(z['dev_active'])[t0].reshape(-1)[0] > 0.5)
        c = np.asarray(z['blk_vla_chunk'][b], np.float32)[:16, :3]
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef()
        for u, lab in br.items():
            tg = lay._egh_target(rig, eef0, u, c)
            e, _ = exposure(kp0, eef0, tg, tau, mem_new, None, TB_new)
            r_old = float(lay._egh_risk(kp0, eef0, [tg], tau, act)[0])
            vf = lay._value_feats(rig, i, [tg[-1]], tau, [len(tg)])[0]                     # value-head features: recomputed along the new path (slow = whole-chunk endpoint, 32 frames)
            R['e'].append(e); R['zeta'].append(np.array([tau / 200., act], np.float32)); R['H'].append(lab['H']); R['H_own'].append(lab['H_own']); R['placed'].append(lab['placed']); R['vfeat'].append(vf)
            R['seed'].append(lab['seed']); R['dev'].append(dv); R['src'].append(src); R['block'].append(b); R['u'].append(u); R['r_old'].append(r_old)
    print(f'  {src}: {len(blocks)} points, samples so far {len(R["H"])}', flush=True); rig.env.close(); del rig   # (2026-10-20) close env per episode (otherwise ~0.3 GB leaks per episode; OOM at 15:35 on 2026-10-20)
np.savez_compressed(out, **{k: np.array(v) for k, v in R.items()})
print('PRIMDATA_DONE', A.cell, len(R['H']), 'hit rate', np.mean(R['H']).round(3) if R['H'] else None)
