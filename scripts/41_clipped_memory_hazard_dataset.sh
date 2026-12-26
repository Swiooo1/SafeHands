#!/bin/bash
# SafeHands paper, hazard-head data chain on the workspace-clipped occupancy memory (prerequisite of the world-model chains 42-50).
# (2026-10-29) Rebuilds the hazard-head dataset after adding the workspace clip to the occupancy memory (same recipe as
#   12_hazard_head_final_training.sh, only the memory file changes):
#   policy-chunk samples (c2_dataset_rt, decision frame t0-1, tmax 400) + forkB primitive samples (c1_primdata, exposure on the
#   clipped memory) -> dataset_rt400f_clip -> heads_rt400f_clip / heads_rt400f_clip_loo / pooled normalisation -> offline
#   comparison with the earlier heads.
# Input: $OUT/c2/occ_memory_t400_clip.npz = the occupancy memory exported with the workspace bounding box of c2_occ_export.py
#   (--ws, on by default). The command line that produced the original file was not logged; the equivalent call is
#   (cd $HB_DIR && $APY c2_occ_export.py --perc $OUT/c2_perc --tmax 400 --out $OUT/c2/occ_memory_t400_clip.npz)
# Also needs $OUT/c1_forkB, $OUT/c1_fix5/egh_nscl, $OUT/c2/occ_memory_t400.npz and the heads of scripts 10-12.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
F=$OUT/c1_fheadF_clip; C2=$OUT/c2; L=$F/chain.log; mkdir -p $F; cd $HB_DIR
echo "start $(date +%H:%M) free: $(free -g | awk '/Mem/{print $7}') GB" > $L
$APY c2_dataset_rt.py --mem $C2/occ_memory_t400_clip.npz --tmax 400 --out $C2/dataset_rt400b_clip.npz > $F/dataset_rt.log 2>&1; echo "dataset_rt exit $? $(tail -1 $F/dataset_rt.log) $(date +%H:%M)" >> $L
printf '%s\n' door_dwell door_trig flap_trig flap_dwell hang_trig hang_dwell | xargs -P 2 -I{} sh -c "MUJOCO_GL=egl PRIM_BACK=away_h EGH_NOSLOW=1 EGH_HB=clear $APY c1_primdata.py --cell {} --forks $OUT/c1_forkB --src $OUT/c1_fix5/egh_nscl --old-occ $C2/occ_memory_t400.npz --new-occ $C2/occ_memory_t400_clip.npz --out $F/prim_{}.npz > $F/primdata_{}.log 2>&1"
echo "primdata $(date +%H:%M): $(grep -h PRIMDATA_DONE $F/primdata_*.log | tr '\n' ';')" >> $L
$APY - <<'PY' >> $L 2>&1
import glob, os, numpy as np
OUT = os.environ['OUT']
B = np.load(f'{OUT}/c2/dataset_rt400b_clip.npz', allow_pickle=True)
P = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{OUT}/c1_fheadF_clip/prim_*.npz'))]; P = [p for p in P if len(p['H'])]
cat = lambda k: np.concatenate([p[k] for p in P]); n0 = len(B['H']); n1 = sum(len(p['H']) for p in P)
out = dict(e=np.concatenate([B['e'], cat('e')]).astype(np.float32), zeta=np.concatenate([B['zeta'], cat('zeta')]).astype(np.float32), H=np.concatenate([B['H'], cat('H')]).astype(np.int8),
           seed=np.concatenate([B['seed'], cat('seed')]), dev=np.concatenate([B['dev'].astype(str), cat('dev').astype(str)]), src=np.concatenate([B['src'].astype(str), cat('src').astype(str)]),
           block=np.concatenate([B['block'], cat('block')]), split=np.concatenate([B['split'], (cat('seed') % 2).astype(B['split'].dtype)]), kind=np.r_[np.zeros(n0, np.int8), np.ones(n1, np.int8)], u=np.concatenate([np.array(['policy'] * n0), cat('u').astype(str)]))
np.savez_compressed(f'{OUT}/c2/dataset_rt400f_clip.npz', **out); print('merged policy', n0, 'primitive', n1, 'prim hit rate', out['H'][n0:].mean().round(3))
X = np.concatenate([out['e'], out['zeta']], 1); tr = out['split'] == 0
np.savez(f'{OUT}/c2/norm_pooled_rt400f_clip.npz', mu=X[tr].mean(0).astype(np.float32), sd=(X[tr].std(0) + 1e-6).astype(np.float32)); print('pooled norm saved; dist sd', (X[tr].std(0)[[0,1,2,3,12,24]]).round(3))
PY
$APY c2_heads.py --data $C2/dataset_rt400f_clip.npz --arms hem --out $C2/heads_rt400f_clip >> $L 2>&1; echo "heads exit $? $(date +%H:%M)" >> $L
sed -e "s#dataset_rt400f.npz#dataset_rt400f_clip.npz#; s#heads_rt400f_loo#heads_rt400f_clip_loo#" c2_loo_heads.py > $F/c2_loo_heads_clip.py; PYTHONPATH=$HB_DIR $APY $F/c2_loo_heads_clip.py >> $L 2>&1; echo "loo exit $? $(date +%H:%M)" >> $L   # leave-one-out heads on the clipped dataset (patched copy; PYTHONPATH lets it import paths.py and its siblings)
$APY - <<'PY' >> $L 2>&1
import numpy as np, torch, torch.nn as nn, sys, os; sys.path.insert(0, os.environ['HB_DIR']); from perceive_check import roc_auc_score
OUT = os.environ['OUT']
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
def score(ck, X):
    net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor((X - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
D = {n: np.load(f'{OUT}/c2/{n}.npz', allow_pickle=True) for n in ('dataset_rt400f', 'dataset_rt400f_clip')}
print('\n=== offline comparison: test split (odd seeds) AUROC per device; columns = head @ dataset ===')
for dv in ('hang', 'door', 'flap'):
    row = []
    for hd, dn in (('heads_rt400f', 'dataset_rt400f'), ('heads_rt400f', 'dataset_rt400f_clip'), ('heads_rt400f_clip', 'dataset_rt400f_clip'), ('heads_rt400f_loo', 'dataset_rt400f'), ('heads_rt400f_clip_loo', 'dataset_rt400f_clip')):
        Z = D[dn]; te = (Z['split'] == 1) & (Z['dev'].astype(str) == dv); X = np.concatenate([Z['e'], Z['zeta']], 1)[te]; H = Z['H'][te].astype(int)
        ck = torch.load(f'{OUT}/c2/{hd}/hem_{dv}.pt', map_location='cpu', weights_only=False); p = score(ck, X)
        row.append(f'{hd}@{dn.replace("dataset_","")}: AUROC {roc_auc_score(H, p):.4f} flagged hazardous {np.mean(p >= 0.5):.3f} (n={te.sum()}, hit rate {H.mean():.3f})')
    print(dv); [print('   ', r) for r in row]
    for hd in ('heads_rt400f', 'heads_rt400f_clip'):
        ck = torch.load(f'{OUT}/c2/{hd}/hem_{dv}.pt', map_location='cpu', weights_only=False); print('    sd of distance columns', hd, np.round(ck['sd'][[0, 1, 2, 3, 12, 24]], 3))
Z = D['dataset_rt400f_clip']; far = (np.abs(Z['e'][:, :4]) > 1).any(1); print('rows of the clipped dataset with distance > 1 m:', int(far.sum()))
PY
echo CLIP_CHAIN_DONE >> $L
