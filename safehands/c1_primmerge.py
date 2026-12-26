"""(2026-10-17): merge policy-chunk samples (dataset_rt400) with decision-point primitive samples (prim_*.npz) into the hazard-head training set; primitive samples are split by seed parity (even train, odd test),
also record kind (0 = policy chunk, 1 = primitive) and the primitive name for separate evaluation. Usage: python c1_primmerge.py"""
import os
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import glob, numpy as np
B = np.load(hb_out('c2/dataset_rt400.npz'), allow_pickle=True)
P = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(hb_out('c1_fix/prim_*_*.npz'))) if 'prim_test' not in f]
P = [p for p in P if len(p['H'])]
cat = lambda k: np.concatenate([p[k] for p in P])
n0 = len(B['H']); n1 = sum(len(p['H']) for p in P)
out = dict(e=np.concatenate([B['e'], cat('e')]).astype(np.float32), zeta=np.concatenate([B['zeta'], cat('zeta')]).astype(np.float32),
           H=np.concatenate([B['H'], cat('H')]).astype(np.int8), seed=np.concatenate([B['seed'], cat('seed')]),
           dev=np.concatenate([B['dev'].astype(str), cat('dev').astype(str)]), src=np.concatenate([B['src'].astype(str), cat('src').astype(str)]),
           block=np.concatenate([B['block'], cat('block')]), split=np.concatenate([B['split'], (cat('seed') % 2).astype(B['split'].dtype)]),
           kind=np.r_[np.zeros(n0, np.int8), np.ones(n1, np.int8)], u=np.concatenate([np.array(['policy'] * n0), cat('u').astype(str)]),
           placed=np.concatenate([np.full(n0, -1), cat('placed')]), r_old=np.concatenate([np.full(n0, np.nan), cat('r_old')]))
np.savez_compressed(hb_out('c2/dataset_rt400p.npz'), **out)
print('merged policy', n0, 'primitive', n1, 'prim hit rate', out['H'][n0:].mean().round(3), 'prim train/test', int((out['split'][n0:] == 0).sum()), int((out['split'][n0:] == 1).sum()))
