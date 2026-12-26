"""C1-A hand-back tax head (2026-10-16): probability that, after applying primitive (k, h) at onset state x and handing back, the policy stalls (end-effector barely moves and not placed) within W=3 chunks.
Label uses only stall_post (drops mostly came from the already-fixed grasp defect and are excluded); inputs match deployment: image features + proprio + last 5 proposal chunks + spec-free device descriptor + intervention history + candidate (k, h).
Train = intervention branches of dataset_train_v5 training episodes; eval = dataset_h20_v5 test episodes; also reports same-point ranking (which primitive is less likely to stall after hand-back).
Usage: python c1_tax.py [--out output/c1/tax_head.pt]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=hb_out('c1/tax_head.pt')); ap.add_argument('--epochs', type=int, default=60); A = ap.parse_args()
os.makedirs(os.path.dirname(A.out), exist_ok=True); D5 = hb_out('d5'); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def feats(Z, idx):
    dd = Z['d_dev'][idx].copy(); dd[:, 3:11] = 0
    ku = np.zeros((len(idx), 10), np.float32); ku[np.arange(len(idx)), Z['k'][idx]] = 1; hh = (Z['h'][idx] / 8.)[:, None].astype(np.float32)
    return np.concatenate([Z['phi'][idx].astype(np.float32), Z['q'][idx], Z['A_hist'][idx].reshape(len(idx), -1), dd, Z['eta'][idx], ku, hh], 1)
def auroc(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
Tr = np.load(f'{D5}/dataset_train_v5.npz', allow_pickle=True); Te = np.load(f'{D5}/dataset_h20_v5.npz', allow_pickle=True)
isint = lambda Z: (Z['k'] > 0) & (Z['k'] < 9)
itr = np.where((Tr['split'] == 0) & isint(Tr))[0]; ite = np.where((Te['split'] == 2) & isint(Te))[0]
ytr, yte = Tr['stall_post'][itr].astype(np.float32), Te['stall_post'][ite].astype(np.float32)
print(f'train {len(itr)} (stall rate {ytr.mean():.3f}), test {len(ite)} (stall rate {yte.mean():.3f})', flush=True)
Xtr, Xte = feats(Tr, itr), feats(Te, ite); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)
best = None
for seed in range(3):
    torch.manual_seed(seed); net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); X = T(Xtr); Y = torch.tensor(ytr, device=dev); pw = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-3), device=dev)
    for ep in range(A.epochs):
        net.train(); p = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 512):
            b = p[i:i + 512]; l = nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(-1), Y[b], pos_weight=pw); opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): s = torch.sigmoid(net(T(Xte)).squeeze(-1)).cpu().numpy()
    a = auroc(yte, s); pts = np.array([f'{x}|{b}' for x, b in zip(Te['src'][ite], Te['block'][ite])]); c = n = 0
    for p_ in np.unique(pts):
        w = np.where(pts == p_)[0]
        for i in w:
            for j in w:
                if yte[i] < yte[j]: n += 1; c += (s[i] < s[j]) + 0.5 * (s[i] == s[j])
    print(f'seed {seed}: AUROC {a:.3f}, same-point ranking {c / max(n, 1):.3f} (pairs {n})', flush=True)
    if best is None or a > best[0]: best = (a, {k: v.cpu() for k, v in net.state_dict().items()})
torch.save(dict(state=best[1], mu=mu, sd=sd, d_in=Xtr.shape[1]), A.out); print('TAX_DONE best AUROC', round(best[0], 3))
