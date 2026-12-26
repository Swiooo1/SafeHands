#!/bin/bash
# SafeHands paper, final hazard heads heads_rt400f.
# Simulates primitive samples per device/schedule cell (c1_primdata.py, labels = hit within 48 frames on the forkB
# continuation branch), merges them with the policy-block samples of dataset_rt400b into dataset_rt400f, trains the
# per-device hazard heads (c2_heads.py --arms hem) and compares them with the earlier heads on held-out primitive samples.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-20) hazard head, fourth version heads_rt400f: primitive-sample label = hit within 48 frames on the forkB branch (final shield continuation), i.e. the deployment criterion; policy-block samples as in dataset_rt400b.
# Motivation: in the batch-2 ablation the old head heads_rt400p (fork-continuation labels) hit 8-10 points less than s2 (simulated hold-in-place labels); the label criterion (what happens after the primitive) sets how conservative the head is.
F=$OUT/c1_fheadF; C2=$OUT/c2; L=$F/chain.log; mkdir -p $F; cd $HB_DIR
echo "start $(date +%H:%M)" > $L
printf '%s\n' door_dwell door_trig flap_trig flap_dwell hang_trig hang_dwell | xargs -P 2 -I{} sh -c "MUJOCO_GL=egl PRIM_BACK=away_h EGH_NOSLOW=1 EGH_HB=clear $APY c1_primdata.py --cell {} --forks $OUT/c1_forkB --src $OUT/c1_fix5/egh_nscl --old-occ $C2/occ_memory_t400.npz --new-occ $C2/occ_memory_t400.npz --out $F/prim_{}.npz > $F/primdata_{}.log 2>&1"
echo "primdata $(date +%H:%M): $(grep -h PRIMDATA_DONE $F/primdata_*.log | tr '\n' ';')" >> $L
$APY - <<'PY' >> $L 2>&1
import glob, os, numpy as np
OUT = os.environ['OUT']
B = np.load(f'{OUT}/c2/dataset_rt400b.npz', allow_pickle=True)
P = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{OUT}/c1_fheadF/prim_*.npz'))]; P = [p for p in P if len(p['H'])]
cat = lambda k: np.concatenate([p[k] for p in P]); n0 = len(B['H']); n1 = sum(len(p['H']) for p in P)
out = dict(e=np.concatenate([B['e'], cat('e')]).astype(np.float32), zeta=np.concatenate([B['zeta'], cat('zeta')]).astype(np.float32), H=np.concatenate([B['H'], cat('H')]).astype(np.int8),
           seed=np.concatenate([B['seed'], cat('seed')]), dev=np.concatenate([B['dev'].astype(str), cat('dev').astype(str)]), src=np.concatenate([B['src'].astype(str), cat('src').astype(str)]),
           block=np.concatenate([B['block'], cat('block')]), split=np.concatenate([B['split'], (cat('seed') % 2).astype(B['split'].dtype)]), kind=np.r_[np.zeros(n0, np.int8), np.ones(n1, np.int8)], u=np.concatenate([np.array(['policy'] * n0), cat('u').astype(str)]))
np.savez_compressed(f'{OUT}/c2/dataset_rt400f.npz', **out); print('merged policy', n0, 'primitive', n1, 'prim hit rate', out['H'][n0:].mean().round(3))
PY
$APY c2_heads.py --data $C2/dataset_rt400f.npz --arms hem --out $C2/heads_rt400f >> $L 2>&1; echo "heads exit $?" >> $L
$APY - <<'PY' >> $L 2>&1
import numpy as np, torch, torch.nn as nn, sys, os; sys.path.insert(0, os.environ['HB_DIR']); from perceive_check import roc_auc_score
OUT = os.environ['OUT']
Z = np.load(f'{OUT}/c2/dataset_rt400f.npz', allow_pickle=True)
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
te = (Z['split'] == 1) & (Z['kind'] == 1); H = Z['H'].astype(int)
for hd in ('heads_rt400p', 'heads_rt400s2', 'heads_rt400f'):
    r = np.full(len(H), np.nan)
    for dv in np.unique(Z['dev']):
        ck = torch.load(f'{OUT}/c2/{hd}/hem_{dv}.pt', map_location='cpu', weights_only=False); net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval(); m = Z['dev'] == dv
        with torch.no_grad(): r[m] = torch.sigmoid(net(torch.tensor((np.concatenate([Z['e'][m], Z['zeta'][m]], 1) - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
    print(f'{hd:14s} held-out forkB primitive samples AUROC {roc_auc_score(H[te], r[te]):.3f}  mean predicted risk {r[te].mean():.3f} (actual hit rate {H[te].mean():.3f})  fraction flagged hazardous (>=0.5) {np.mean(r[te] >= 0.5):.2f}')
PY
echo FHEAD_DONE >> $L
