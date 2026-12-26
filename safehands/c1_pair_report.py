"""Generic paired summary (2026-10-20): each arm vs no shield, paired per episode by seed; reports success rate / safe success rate (placed and that piece never hit) / hit rate (per swing-out) and the paired difference with 95% bootstrap CI.
Usage: python c1_pair_report.py --root output/c1_abl --arms final,abl_nofb,... [--none output/e2_main/none] [--s0 9636 --s1 9659] [--scheds trig,dwell]"""
import os
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import argparse, glob, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--arms', required=True); ap.add_argument('--none', default=hb_out('e2_main/none'))
ap.add_argument('--s0', type=int, default=9636); ap.add_argument('--s1', type=int, default=9659); ap.add_argument('--scheds', default='trig,dwell'); ap.add_argument('--dev', default='', help='only one device (door/flap/hang); empty = all three devices pooled'); A = ap.parse_args()
rng = np.random.default_rng(0); arms = A.arms.split(',')
def st(f):
    z = np.load(f, allow_pickle=True); pl = np.asarray(z['meta_placed'], float); pc = z['piece'].astype(int); act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; ex = z['blk_exec'].astype(int)
    on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]; w = h = 0
    for o in on:
        e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); w += 1; h += bool(hit[o:e].any())
    ss = np.mean([bool(pl[p]) and not hit[pc == p].any() for p in range(len(pl))])
    return dict(sr=pl.mean(), ss=ss, h=h, w=w, iv=int((ex == 6).sum()))
def ci(d): bs = [rng.choice(d, len(d)).mean() for _ in range(3000)]; return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for sch in A.scheds.split(','):
    D = collections.defaultdict(dict)
    for arm in ['none'] + arms:
        root = A.none if arm == 'none' else f'{A.root}/{arm}'
        for f in glob.glob(f'{root}/{A.dev or "*"}_{sch}/*.npz'):
            s = int(f[-9:-4])
            if A.s0 <= s <= A.s1:
                try: D[(f.split('/')[-2], s)][arm] = st(f)
                except Exception: pass
    print(f'== {A.dev or "all devices"} {sch} (seeds {A.s0}-{A.s1}; each arm paired with none, episode count depends on completion)')
    for arm in ['none'] + arms:
        K = [k for k, v in D.items() if 'none' in v and arm in v]
        if not K: continue
        sr = np.array([D[k][arm]['sr'] for k in K]); ss = np.array([D[k][arm]['ss'] for k in K]); hr = np.array([D[k][arm]['h'] / max(D[k][arm]['w'], 1) for k in K]); iv = np.mean([D[k][arm]['iv'] for k in K])
        line = f'  {arm:14s} n={len(K):3d} SR {100*sr.mean():5.1f}%  safe SR {100*ss.mean():5.1f}%  hit rate {100*hr.mean():5.1f}%  interv. chunks/episode {iv:4.1f}'
        if arm != 'none':
            for name, a, key in (('SR', sr, 'sr'), ('safe SR', ss, 'ss')):
                d = 100 * (a - np.array([D[k]['none'][key] for k in K])); lo, hi = ci(d); line += f' | {name} diff {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]'
            d = 100 * (hr - np.array([D[k]['none']['h'] / max(D[k]['none']['w'], 1) for k in K])); lo, hi = ci(d); line += f' | hit diff {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]'
        print(line)
