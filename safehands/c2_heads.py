"""Offline comparison of C2 hazard heads (2026-10-15): the same set of executed windows (no censoring), comparing
  hem : reads only exposure e (36) + device state zeta (2: frames-since-onset/200, active)  -- the HEM-CL input constraint (the older c2_dataset.py offline set carries a third 'device visible' bit; the head reads whatever width the npz has)
  obs : reads observations = image features (1024) + proprio (41) + action chunk (240) + zeta -- a conventional "observation-reading" hazard head
  geo : reads only the nearest-distance scalar of e (learning-free threshold baseline; AUROC uses -dmin directly)
One head per device class (hazard heads are split by device w); test set = odd seeds.
Usage: python c2_heads.py --data output/c2/dataset.npz [--arms hem obs] [--out output/c2/heads]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset.npz')); ap.add_argument('--arms', nargs='+', default=['hem', 'obs'])
ap.add_argument('--out', default=hb_out('c2/heads')); ap.add_argument('--epochs', type=int, default=300); ap.add_argument('--seed', type=int, default=0)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
Z = np.load(A.data, allow_pickle=True)

def feats(arm, idx):
    if arm == 'hem': return np.concatenate([Z['e'][idx], Z['zeta'][idx]], 1)
    if arm == 'hem1': return np.concatenate([Z['e'][idx][:, :12], Z['zeta'][idx]], 1)     # (2026-10-16) use chunk-1 exposure only (no guess for chunks 2-3)
    if arm == 'obs': return np.concatenate([Z['phi'][idx].astype(np.float32), Z['q'][idx], Z['chunk'][idx], Z['zeta'][idx]], 1)
    raise ValueError(arm)

class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)

def fit(X, y, Xv, yv, epochs):
    mu, sd = X.mean(0), X.std(0) + 1e-6; T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)
    Xt, yt, Xvt = T(X), torch.tensor(y, dtype=torch.float32, device=dev), T(Xv)
    net = Head(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); best = (-1, None)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]; loss = nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 9 and 0 < yv.sum() < len(yv):
            net.eval()
            with torch.no_grad(): a = roc_auc_score(yv, net(Xvt).cpu().numpy())
            if a > best[0]: best = (a, {k: v.clone() for k, v in net.state_dict().items()})
    if best[1] is not None: net.load_state_dict(best[1])
    net.eval(); return net, (mu, sd)

def predict(net, st, X):
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor((X - st[0]) / st[1], dtype=torch.float32, device=dev))).cpu().numpy()

res = {}; H = Z['H']; split = Z['split']; rng = np.random.default_rng(A.seed)
for dv in np.unique(Z['dev']):
    tr = np.where((Z['dev'] == dv) & (split == 0))[0]; te = np.where((Z['dev'] == dv) & (split == 1))[0]
    va_mask = rng.random(len(tr)) < 0.15; va, tr2 = tr[va_mask], tr[~va_mask]
    r = dict(n_train=int(len(tr)), n_test=int(len(te)), hit_rate_test=float(H[te].mean()))
    r['geo'] = roc_auc_score(H[te], -Z['e'][te][:, [0, 12, 24]].min(1))
    for arm in A.arms:
        net, st = fit(feats(arm, tr2), H[tr2], feats(arm, va), H[va], A.epochs)
        p = predict(net, st, feats(arm, te)); r[arm] = roc_auc_score(H[te], p)
        torch.save(dict(state=net.state_dict(), mu=st[0], sd=st[1], arm=arm, dev=str(dv)), f'{A.out}/{arm}_{dv}.pt')
    res[str(dv)] = r; print(dv, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False), flush=True)
json.dump(res, open(f'{A.out}/result.json', 'w'), indent=1, ensure_ascii=False); print('C2_HEADS_DONE')
