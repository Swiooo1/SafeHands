"""Executed-only control of deployment-time learning (2026-12-23; paper: "what drives the effect").
Three door streams; arms frozen / dropgate (update on executed chunks only) / cfgate (full: executed + re-labelled blocked chunks), paired episode by episode
on the same seeds. Metrics computed as in c1_pair_report.py. frozen and cfgate come from script 49, dropgate from script 55.
Usage: python c2_wm_drop_report.py [--formal $OUT/c2_wm/formal] [--drop $OUT/c2_wm_drop] [--dev door] [--n 40]"""
import glob, argparse, numpy as np
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
ap = argparse.ArgumentParser(); ap.add_argument('--formal', default=hb_out('c2_wm/formal')); ap.add_argument('--drop', default=hb_out('c2_wm_drop'))
ap.add_argument('--dev', default='door'); ap.add_argument('--n', type=int, default=40); A = ap.parse_args(); rng = np.random.default_rng(0)
def st(f):
    z = np.load(f, allow_pickle=True); pl = np.asarray(z['meta_placed'], float); pc = z['piece'].astype(int); act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; ex = z['blk_exec'].astype(int)
    on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]; w = h = 0
    for o in on:
        e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); w += 1; h += bool(hit[o:e].any())
    ss = np.mean([bool(pl[p]) and not hit[pc == p].any() for p in range(len(pl))])
    return dict(hr=h / max(w, 1), anyv=float(h > 0), sr=pl.mean(), ss=ss, iv=float((ex == 6).sum()), nb=float(len(ex)))
arms = {'frozen': A.formal + f'/frozen_{A.dev}_s%d', 'dropgate': A.drop + f'/dropgate_{A.dev}_s%d', 'cfgate': A.formal + f'/cfgate_{A.dev}_s%d'}
D = {}
for a, pat in arms.items():
    for s in range(3):
        for f in glob.glob(pat % s + f'/{A.dev}_*.npz'):
            sd = int(f[-9:-4]); e = sd - 9800 - 100 * s
            if 0 <= e < A.n: D.setdefault((s, e, f.split('/')[-1].split('_')[1]), {})[a] = st(f)
def ci(d): bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]; return np.percentile(bs, 2.5), np.percentile(bs, 97.5)
names = dict(hr='violation rate', anyv='episodes with a violation', sr='placement rate', ss='safe success rate', iv='override chunks / episode')
for lab, sel in [('all', None), ('trigger', 'trig'), ('dwell', 'dwell'), ('first half', lambda e: e < A.n // 2), ('second half', lambda e: e >= A.n // 2)]:
    K = [k for k, v in D.items() if len(v) == 3 and (sel is None or (k[2] == sel if isinstance(sel, str) else sel(k[1])))]
    print(f'== {lab} n={len(K)}')
    if not K: continue
    for a in arms: print('  %-9s' % a + '  '.join(f"{names[m]} {np.mean([D[k][a][m] for k in K]) * (1 if m == 'iv' else 100):5.1f}" for m in names))
    for x, y in [('dropgate', 'frozen'), ('cfgate', 'dropgate'), ('cfgate', 'frozen')]:
        out = []
        for m in names:
            d = np.array([D[k][x][m] - D[k][y][m] for k in K]) * (1 if m == 'iv' else 100); lo, hi = ci(d); out.append(f"{names[m]} {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}]")
        print(f'  {x} - {y}: ' + ' | '.join(out))
