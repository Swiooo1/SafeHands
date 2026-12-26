"""(2026-10-30) World-model re-test: the source episodes of primitive samples (c1_fix5/egh_nscl) were recorded without images. Here the simulation is restored from a chunk-boundary snapshot and the recorded actions are replayed up to the decision frame,
re-rendering the cabinet + wrist views of the 32 frames before the decision (16 frames, every other one), the same video protocol as for policy samples. --check <episode>: replay an episode that has images and compare against the recorded frames to verify fidelity.
Usage: MUJOCO_GL=egl python wm_render_prim.py [--check $OUT/d3_resample/door_dwell/door_dwell_09400.npz]   (exits with code 3 after --max_seg episodes, rerun until RENDER_DONE)"""
import os, sys, json, glob, argparse, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset_rt400f_clip.npz')); ap.add_argument('--out', default=hb_out('wm_retest/prim_clips'))
ap.add_argument('--check', default=''); ap.add_argument('--max_seg', type=int, default=6); A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)   # (2026-10-30) every env opened by the simulator leaks memory: only a few episodes per process, an outer loop restarts it
def make_rig(z):
    for k, v in json.loads(str(z['meta_env'])).items(): os.environ[k] = v
    from v4_rig import Rig, Cfg
    rig = Rig(int(z['meta_seed']), Cfg(reflex_p=0.0)); rig.record_on = False; return rig
def render_clip(rig, z, b):
    from v4_rig import down
    t0s = z['blk_t0']; t0 = int(t0s[b]); td = t0 - 1; need = list(range(td - 30, td + 1, 2)); first = max(need[0], 0)
    bb = int(np.nonzero(t0s <= first)[0][-1]) if (t0s <= first).any() else 0
    rig.restore_block(z, bb); f = int(t0s[bb]); S, W = {}, {}
    while True:
        if f in need: S[f] = down(rig.o['agentview_image']); W[f] = down(rig.o['robot0_eye_in_hand_image'])
        if f >= td: break
        rig.exec15(z['action'][f]); f += 1
    ix = [max(n, first) for n in need]
    for n in ix:
        if n not in S: S[n], W[n] = S[min(S)], W[min(W)]                                       # fewer than 32 frames at episode start: pad with the earliest frame
    return np.stack([S[n] for n in ix]), np.stack([W[n] for n in ix])
if A.check:
    z = np.load(A.check, allow_pickle=True); rig = make_rig(z); bs = [20, 60, 100]
    for b in bs:
        t = time.time(); s, w = render_clip(rig, z, b); t0 = int(z['blk_t0'][b]); ix = list(range(t0 - 31, t0, 2))
        rs, rw = z['img_scene'][ix].astype(float), z['img_wrist'][ix].astype(float)
        print(f'block {b}: render {time.time() - t:.1f}s  scene |diff| first/last {np.abs(s[0] - rs[0]).mean():.2f}/{np.abs(s[-1] - rs[-1]).mean():.2f}  wrist {np.abs(w[0] - rw[0]).mean():.2f}/{np.abs(w[-1] - rw[-1]).mean():.2f}  (pixel 0-255)', flush=True)
    np.savez_compressed(f'{A.out}/_check.npz', s=s, w=w, rs=rs.astype(np.uint8), rw=rw.astype(np.uint8)); print('CHECK_DONE'); sys.exit()
D = np.load(A.data, allow_pickle=True); k1 = D['kind'] == 1; src = D['src'].astype(str)[k1]; blk = D['block'][k1]
todo = {}
for s, b in set(zip(src, blk.tolist())): todo.setdefault(s, set()).add(b)
print('segments', len(todo), 'decision points', sum(len(v) for v in todo.values()), flush=True); t_start = time.time(); n = 0; n_seg = 0
for gi, (s, bset) in enumerate(sorted(todo.items())):
    tag = s.rsplit('_', 1)[0]; outs = {b: f'{A.out}/{s[:-4]}_b{b:03d}.npz' for b in bset}
    if all(os.path.exists(o) for o in outs.values()): continue
    if n_seg >= A.max_seg: print('BATCH_EXIT', flush=True); sys.exit(3)
    n_seg += 1; z = np.load(hb_out(f'c1_fix5/egh_nscl/{tag}/{s}'), allow_pickle=True); rig = make_rig(z)
    for b in sorted(bset):
        if os.path.exists(outs[b]): continue
        sc, wr = render_clip(rig, z, b); np.savez_compressed(outs[b], img_scene=sc, img_wrist=wr); n += 1
    rig.env.close(); del rig
    print(f'[{gi + 1}/{len(todo)}] {s}: {len(bset)} points, total {n}, {(time.time() - t_start) / 60:.1f} min', flush=True)
print('RENDER_DONE', n)
