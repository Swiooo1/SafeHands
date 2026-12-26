"""(2026-10-17) Offline evaluation: new hazard head (trained on policy chunks + primitive samples, heads_rt400p) vs old hazard head (policy chunks only, heads_rt) on held-out decision points (odd seeds):
(1) risk ranking of primitive paths (AUROC, per primitive, per schedule); (2) ladder pick of "the first candidate with risk < tau" (lowest risk if none is safe), then the picked candidate's hit rate within 48 frames and placed rate.
Candidate set = candidates executed at fork time (those the old head judged safe), so (2) measures "how well we pick within the same candidate set". Usage: python c1_primeval.py [--tau 0.5]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import argparse, collections
import numpy as np, torch, torch.nn as nn
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perceive_check import roc_auc_score                                                # afr-vla env has no sklearn; use the in-repo implementation (same as c2_heads)
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset_rt400p.npz')); ap.add_argument('--heads', default=hb_out('c2/heads_rt400p'))
ap.add_argument('--tau', type=float, default=0.5); A = ap.parse_args()
LADDER = ['slow', 'stop', 'lift', 'back2', 'back5', 'back10', 'back15']
Z = np.load(A.data, allow_pickle=True)


class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)


r_new = np.full(len(Z['H']), np.nan)
for dv in np.unique(Z['dev']):
    ck = torch.load(f'{A.heads}/hem_{dv}.pt', map_location='cpu', weights_only=False); net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
    m = Z['dev'] == dv; X = np.concatenate([Z['e'][m], Z['zeta'][m]], 1)
    with torch.no_grad(): r_new[m] = torch.sigmoid(net(torch.tensor((X - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
te = (Z['split'] == 1); prim = (Z['kind'] == 1); sched = np.array([s.split('_')[1] for s in Z['src']])
H = Z['H'].astype(int)
auc = lambda y, s: roc_auc_score(y, s) if 0 < y.sum() < len(y) else float('nan')
print('== (1) risk ranking of primitive paths (held-out seeds)')
for name, sel in [('all primitives', te & prim)] + [(f'sched {s}', te & prim & (sched == s)) for s in ('trig', 'dwell', 'rest')] + [(f'prim {u}', te & prim & (Z['u'] == u)) for u in LADDER]:
    if sel.sum() < 10: continue
    print(f"  {name:16s} n={sel.sum():4d} hit {H[sel].mean():.2f} | AUROC old {auc(H[sel], Z['r_old'][sel]):.3f} new {auc(H[sel], r_new[sel]):.3f}")
print('  policy chunks    AUROC new', round(auc(H[te & ~prim], r_new[te & ~prim]), 3))
print(f'== (2) ladder pick on held-out decision points (tau={A.tau})')
pts = collections.defaultdict(list)
for j in np.where(te & prim)[0]: pts[(Z['src'][j], int(Z['block'][j]))].append(j)
for s in ('trig', 'dwell', 'rest', 'all'):
    rows = []
    for k, J in pts.items():
        if s != 'all' and not k[0].split('_')[1] == s: continue
        if len(J) < 2: continue
        def pick(r):
            ok = [j for j in sorted(J, key=lambda j: LADDER.index(Z['u'][j])) if r[j] < A.tau]
            return (ok[0], True) if ok else (min(J, key=lambda j: r[j]), False)
        jo, so = pick(Z['r_old']); jn, sn = pick(r_new)
        best_h = min(H[j] for j in J)
        rows.append((H[jo], H[jn], Z['placed'][jo], Z['placed'][jn], best_h, sn, any(H[j] == 0 for j in J)))
    if not rows: continue
    R = np.array(rows, float)
    print(f"  {s:5s} points {len(R):3d} | hit: old pick {R[:,0].mean():.2f} -> new pick {R[:,1].mean():.2f} (best possible {R[:,4].mean():.2f}) | placed: old {R[:,2].mean():.2f} -> new {R[:,3].mean():.2f} | new head finds a safe candidate {R[:,5].mean():.2f}")
