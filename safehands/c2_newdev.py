"""C2 new-device online learning curve (2026-10-15, replay version of T-B/T-C): hold out one device class as the "device that newly appears after deployment".
The head is first trained on the training episodes of the other two devices (no hit label of the new device is given); the new device's training episodes are then released and executed in order, and after each episode the head is fine-tuned on the ground truth of the new device's executed windows;
AUROC vs. episode count is recorded on the new device's fixed test set (odd seeds). Compares hem (exposure only) with obs (observations), each with "init from old devices" vs. "from scratch".
The occupancy memory in the exposure comes from perception (label-free) and is available from episode 0 -- this is why hem can start with zero labels.
Usage: python c2_newdev.py --data output/c2/dataset_all.npz [--out output/c2/newdev.json]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset_all.npz')); ap.add_argument('--out', default='')
ap.add_argument('--streams', type=int, default=3); ap.add_argument('--pre-epochs', type=int, default=100); ap.add_argument('--ft-epochs', type=int, default=20)
ap.add_argument('--marks', default='0,1,2,4,8,16,32'); A = ap.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); MARKS = [int(x) for x in A.marks.split(',')]
Z = np.load(A.data, allow_pickle=True); H = Z['H'].astype(np.float32); D = Z['dev']; SP = Z['split']
def X_of(inp, idx):
    if inp == 'hem': return np.concatenate([Z['e'][idx], Z['zeta'][idx]], 1)
    return np.concatenate([Z['phi'][idx].astype(np.float32), Z['q'][idx], Z['chunk'][idx], Z['zeta'][idx]], 1)
def head(d): return nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1)).to(dev)
def train(net, opt, X, y, epochs):
    net.train(); X = torch.tensor(X, dtype=torch.float32, device=dev); y = torch.tensor(y, dtype=torch.float32, device=dev)
    for _ in range(epochs):
        p = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 128):
            b = p[i:i + 128]; l = nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(-1), y[b]); opt.zero_grad(); l.backward(); opt.step()
    net.eval()
def auc(net, X, y):
    with torch.no_grad(): return roc_auc_score(y, net(torch.tensor(X, dtype=torch.float32, device=dev)).squeeze(-1).cpu().numpy())

OUT = {}
for held in np.unique(D):
    old = np.where((D != held) & (SP == 0))[0]; te = np.where((D == held) & (SP == 1))[0]
    eps = sorted({s for s in Z['src'][(D == held) & (SP == 0)]})
    for inp in ('hem', 'obs'):
        Xall = X_of(inp, np.arange(len(H))); mu, sd = Xall[old].mean(0), Xall[old].std(0) + 1e-6; N = lambda a: (a - mu) / sd
        for init in ('old', 'scratch'):
            curves = []
            for s in range(A.streams):
                torch.manual_seed(s); order = list(np.random.default_rng(200 + s).permutation(eps)); net = head(Xall.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
                if init == 'old': train(net, opt, N(Xall[old]), H[old], A.pre_epochs)
                cur = {}; seen = []
                if 0 in MARKS: cur[0] = auc(net, N(Xall[te]), H[te]) if init == 'old' else 0.5
                for k, ep in enumerate(order, 1):
                    seen += list(np.where((Z['src'] == ep))[0]); ys = H[seen]
                    if 0 < ys.sum() < len(ys):
                        rep = old[np.random.default_rng(k).choice(len(old), min(len(old), len(seen)), replace=False)] if init == 'old' else np.zeros(0, int)   # replay old-device samples to prevent forgetting
                        idx = np.concatenate([np.array(seen), rep]); train(net, opt, N(Xall[idx]), H[idx], A.ft_epochs)
                    if k in MARKS: cur[k] = auc(net, N(Xall[te]), H[te])
                curves.append(cur)
            key = f'{held}|{inp}|{init}'; OUT[key] = curves
            m = {k: float(np.mean([c[k] for c in curves if k in c])) for k in MARKS if any(k in c for c in curves)}
            print(f'new device {held:5s} {inp:3s} init {init:7s} AUROC vs. new-device episodes: ' + '  '.join(f'{k}:{v:.3f}' for k, v in m.items()), flush=True)
if A.out: json.dump(OUT, open(A.out, 'w'), indent=1)
print('C2_NEWDEV_DONE')
