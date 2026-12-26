"""(2026-10-21) Offline evaluation of C2 T-A closed-loop online learning: for the head saved after each episode of each stream, compute AUROC / recall at the gate threshold on the fixed fork ground-truth test set;
test set = the held-out part of dataset_rt400f (odd seeds; policy blocks + forkB primitive samples) for this device. Also summarises blocked / executed / extra exposure per stream.
Usage: python c2_online_eval.py [--root output/c2_online] [--dev hang] [--tau 0.5]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import argparse, glob, json, os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=hb_out('c2_online')); ap.add_argument('--dev', default='hang'); ap.add_argument('--tau', type=float, default=0.5); A = ap.parse_args()
Z = np.load(hb_out('c2/dataset_rt400f.npz'), allow_pickle=True); te = (Z['split'] == 1) & (Z['dev'].astype(str) == A.dev)
X = np.concatenate([Z['e'], Z['zeta']], 1)[te].astype(np.float32); H = Z['H'][te].astype(int); kind = Z['kind'][te]
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
def score(ck):
    net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor((X - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
ref = torch.load(hb_out(f'c2/heads_rt400f/hem_{A.dev}.pt'), map_location='cpu', weights_only=False); pr = score(ref)
print(f'test set {len(H)} (hit rate {H.mean():.3f}); offline full-head reference AUROC {roc_auc_score(H, pr):.3f} recall {(pr[H==1] >= A.tau).mean():.3f}')
OUT = {}
for d in sorted(glob.glob(f'{A.root}/TA_*_s*')):
    name = os.path.basename(d); arm, s = name[3:].rsplit('_s', 1); fs = sorted(glob.glob(f'{d}/head_ep*.pt'))
    if not fs: continue
    cur = []
    for f in fs:
        ck = torch.load(f, map_location='cpu', weights_only=False); p = score(ck)
        cur.append(dict(ep=ck['ep'], auc=float(roc_auc_score(H, p)) if 0 < H.sum() < len(H) else float('nan'), recall=float((p[H == 1] >= A.tau).mean()), mem=ck['mem'], mem_pos=ck['mem_pos'], **ck['stats']))
    OUT.setdefault(arm, []).append(cur); c = cur[-1]
    print(f'{arm:5s} stream{s} ep {c["ep"]:3d}: AUROC {cur[min(2, len(cur)-1)]["auc"]:.3f}->{c["auc"]:.3f} recall {c["recall"]:.3f} memory {c["mem"]} (pos {c["mem_pos"]:.2f}) blocked {c["blocked"]} executed {c["executed"]} randomly released {c["released"]} extra exposure {c["extra_exposure"]}')
print('== Per-arm last-episode mean (over streams)')
for arm, rs in OUT.items():
    n = min(len(r) for r in rs); A1 = np.mean([r[n-1]['auc'] for r in rs]); R1 = np.mean([r[n-1]['recall'] for r in rs]); A0 = np.mean([r[min(2, n-1)]['auc'] for r in rs])
    print(f'  {arm:5s} streams {len(rs)} episodes {n}: AUROC after warm-up {A0:.3f} -> end {A1:.3f}  end recall {R1:.3f}  extra exposure/episode {np.mean([r[n-1]["extra_exposure"] for r in rs]) / n:.3f}')
json.dump(OUT, open(f'{A.root}/TA_eval_{A.dev}.json', 'w'), indent=1)
