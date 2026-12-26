"""(2026-10-22) C2 handle 2: threshold calibration under censoring. For the last-episode head of each T-A arm, report on the fixed fork ground-truth set (hang):
(1) recall/alarm rate at the fixed threshold 0.5; (2) recall at the alarm rate matched to the full head (ranking quality); (3) recall/alarm rate on the ground-truth set at a threshold calibrated from each arm's own memory (labels available in deployment) = the largest threshold whose memory recall >= target.
The drop arm's memory has almost no positives -> the threshold cannot be calibrated or is biased; the hindsight arm's memory has hindsight positives -> it can."""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import glob, numpy as np, torch, torch.nn as nn, os
from perceive_check import roc_auc_score
Z = np.load(hb_out('c2/dataset_rt400f.npz'), allow_pickle=True); te = (Z['split'] == 1) & (Z['dev'].astype(str) == 'hang')
X = np.concatenate([Z['e'], Z['zeta']], 1)[te].astype(np.float32); H = Z['H'][te].astype(int)
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
def score(ck, Xq):
    net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor((Xq - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
ref = torch.load(hb_out('c2/heads_rt400f/hem_hang.pt'), map_location='cpu', weights_only=False); pr = score(ref, X)
alarm_ref = (pr >= 0.5).mean(); print(f'full head: AUROC {roc_auc_score(H, pr):.3f} recall@0.5 {(pr[H==1]>=0.5).mean():.3f} alarm rate {alarm_ref:.3f}')
TARGET = 0.65
print(f'{"arm":6s}{"str":3s} AUROC  recall@0.5 alarm@0.5 | matched-alarm recall | mem pos  self thr  gt recall  gt alarm')
rows = {}
for d in sorted(glob.glob(hb_out('c2_online/TA_*_s*'))):
    arm, s = os.path.basename(d)[3:].rsplit('_s', 1); ck = torch.load(sorted(glob.glob(f'{d}/head_ep*.pt'))[-1], map_location='cpu', weights_only=False)
    p = score(ck, X); auc = roc_auc_score(H, p); r5 = (p[H==1] >= 0.5).mean(); a5 = (p >= 0.5).mean()
    thr_m = np.quantile(p, 1 - alarm_ref); r_m = (p[H==1] >= thr_m).mean()
    MX, MY = np.array(ck['MX'], np.float32), np.array(ck['MY'])
    if MY.sum() > 0:
        pm = score(ck, MX); pos = np.sort(pm[MY == 1]); thr_s = pos[max(0, int(np.floor((1 - TARGET) * len(pos))))]   # largest threshold whose memory recall >= TARGET
        r_s = (p[H==1] >= thr_s).mean(); a_s = (p >= thr_s).mean(); ts = f'{thr_s:.3f}'
    else: r_s = a_s = float('nan'); ts = 'no pos'
    print(f'{arm:6s}{s:3s} {auc:.3f}  {r5:.3f}    {a5:.3f}   |    {r_m:.3f}        | {MY.mean():.3f}    {ts:>8s}   {r_s:.3f}     {a_s:.3f}')
    rows.setdefault(arm, []).append((auc, r5, a5, r_m, r_s, a_s))
print('== Arm means'); 
for arm, R in rows.items(): R = np.array(R); print(f'{arm:6s} AUROC {R[:,0].mean():.3f} recall@0.5 {R[:,1].mean():.3f} alarm@0.5 {R[:,2].mean():.3f} | matched-alarm recall {R[:,3].mean():.3f} | self thr -> gt recall {np.nanmean(R[:,4]):.3f} alarm rate {np.nanmean(R[:,5]):.3f}')
