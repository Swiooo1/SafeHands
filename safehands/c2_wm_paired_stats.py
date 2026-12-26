"""Paired statistics for the C2 online-learning runs on the world-model readout head (scripts 49/50).

Every arm runs the same (device, schedule, stream seed, episode seed) grid, so each learning-arm episode is paired with
the frozen-head episode of the same key. Per episode:
  hit rate      = device swings with at least one arm/hand hit / device swings
  any-hit       = 1 if any swing of the episode was hit
  success       = placed pieces / 3
  safe success  = pieces that were placed and had no hit while that piece was being handled / 3
  interventions = number of chunks executed by the shield
Reports the mean per arm and the paired difference to the reference arm with a 95% bootstrap interval over episodes.

Usage (from safehands/):
  python c2_wm_paired_stats.py                                      # $OUT/c2_wm/formal, arms frozen,hind,cf,cfgate, devices hang,door,flap
  python c2_wm_paired_stats.py --root <dir> --arms frozen,cfgate --devs flaph
"""
import argparse, glob, os
import numpy as np
from paths import out as hb_out

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=hb_out('c2_wm', 'formal')); ap.add_argument('--arms', default='frozen,hind,cf,cfgate', help='first arm is the reference')
ap.add_argument('--devs', default='hang,door,flap'); ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--seed', type=int, default=0)
A = ap.parse_args(); ARMS = A.arms.split(','); DEVS = A.devs.split(','); rng = np.random.default_rng(A.seed)
KEYS = (('hit', 'hit rate', 100), ('any', 'any-hit episodes', 100), ('sr', 'success', 100), ('safe', 'safe success', 100), ('iv', 'interventions/episode', 1))

def episode(f):
    z = np.load(f, allow_pickle=True); pl = np.asarray(z['meta_placed'], float); act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; pc = z['piece']
    on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]; w = h = 0
    for o in on:                                                                             # one window per device swing
        e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); w += 1; h += bool(hit[o:e].any())
    safe = np.mean([pl[k] * (not hit[pc == k].any()) for k in range(len(pl))])
    return dict(hit=h / max(w, 1), any=float(h > 0), sr=pl.mean(), safe=safe, iv=float((z['blk_exec'] == 6).sum()))

D = {}
for a in ARMS:
    for dv in DEVS:
        for d in glob.glob(os.path.join(A.root, f'{a}_{dv}_s*')):
            for f in glob.glob(os.path.join(d, '*.npz')):
                b = os.path.basename(f)[:-4].split('_'); D[(a, dv, b[1], d.rsplit('_', 1)[-1], b[2])] = episode(f)   # (arm, device, schedule, stream, episode seed)

def report(title, sel):
    ref = {k[1:]: v for k, v in D.items() if k[0] == ARMS[0] and sel(k)}
    if not ref: return
    print('=====', title)
    for a in ARMS:
        R = {k[1:]: v for k, v in D.items() if k[0] == a and sel(k)}
        if not R: continue
        line = f'{a:8s} n={len(R):3d} ' + ' '.join(f'{name} {sc * np.mean([v[m] for v in R.values()]):5.1f}' for m, name, sc in KEYS)
        if a != ARMS[0]:
            ks = [k for k in R if k in ref]
            for m, name, sc in KEYS:
                d = np.array([R[k][m] - ref[k][m] for k in ks]); bs = [rng.choice(d, len(d)).mean() for _ in range(A.boot)]
                line += f' | d {name} {sc * d.mean():+5.1f} [{sc * np.percentile(bs, 2.5):+5.1f},{sc * np.percentile(bs, 97.5):+5.1f}]'
        print(line)

for sch in ('all', 'trig', 'dwell'): report(f'pooled {sch}', lambda k, s=sch: s == 'all' or k[2] == s)
for dv in DEVS:
    for sch in ('all', 'trig', 'dwell'): report(f'{dv} {sch}', lambda k, s=sch, v=dv: k[1] == v and (s == 'all' or k[2] == s))
