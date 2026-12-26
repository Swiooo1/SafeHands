"""(2026-10-21) Leave-one-device-out hazard heads for C2 T-C zero-label transfer (closed-loop version): for each device X, train a head only on samples of the other two devices (policy blocks + forkB primitive samples), save it as hem_X.pt,
and deploy it in the closed loop on device X (no hit label of X is given). Compared with the full heads heads_rt400f on the same seeds. Usage: python c2_loo_heads.py"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
Z = np.load(hb_out('c2/dataset_rt400f.npz'), allow_pickle=True); OUT = hb_out('c2/heads_rt400f_loo'); os.makedirs(OUT, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(0); np.random.seed(0)
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
X = np.concatenate([Z['e'], Z['zeta']], 1).astype(np.float32); H = Z['H'].astype(np.float32); D = Z['dev'].astype(str); SP = Z['split']
res = {}
for x in np.unique(D):
    tr = (D != x) & (SP == 0); te_x = (D == x) & (SP == 1)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)
    net = Head(X.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); Xt, yt = T(X[tr]), torch.tensor(H[tr], device=dev)
    for ep in range(300):
        net.train(); perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]; loss = nn.functional.binary_cross_entropy_with_logits(net(Xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): p = torch.sigmoid(net(T(X[te_x]))).cpu().numpy()
    auc = roc_auc_score(H[te_x], p); res[x] = dict(auc_zero_label=float(auc), n_train=int(tr.sum()), n_test=int(te_x.sum()))
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, arm='hem', dev=x, loo=True), f'{OUT}/hem_{x}.pt'); print(x, 'zero-label AUROC on its own test set', round(auc, 3), flush=True)
json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1); print('LOO_DONE')
