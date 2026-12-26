"""(2026-10-31) Offline check of the readout-style interface (uses the latent states runs/<tag>_lat.npz dumped by wm_train):
(1) frozen backbone, learn the readout head only: on the strict leave-one-out backbone WpreS_<d> (never saw device d), retrain the readout head from the training samples of d only (a fraction f of the source episodes) and see how much test AUROC on d is recovered (upper bound for C2 online learning that updates only the readout head)
(2) control-source probe: can the rollout states tell policy-chunk branches from primitive branches; per-control-source AUROC and calibration gap of the hazard head
Usage: python wm_readout.py  -> $OUT/wm_retest/readout.json"""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
R = hb_out('wm_retest'); dev = torch.device('cuda')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
def logreg(Xtr, ytr, Xte, wd=1e-3):                                                           # linear probe (logistic regression in torch, full-batch LBFGS)
    Xtr, Xte, y = torch.from_numpy(Xtr).float().to(dev), torch.from_numpy(Xte).float().to(dev), torch.from_numpy(ytr).float().to(dev)
    w = torch.zeros(Xtr.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True); opt = torch.optim.LBFGS([w, b], max_iter=500)
    def cl(): opt.zero_grad(); l = F.binary_cross_entropy_with_logits(Xtr @ w + b, y) + wd * (w ** 2).sum(); l.backward(); return l
    opt.step(cl)
    with torch.no_grad(): return torch.sigmoid(Xte @ w + b).cpu().numpy()
D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True)
DEV = D['dev'].astype(str); SP = D['split']; SRC = D['src'].astype(str); H = D['H'].astype(np.float32); KIND = D['kind']
E = np.concatenate([D['e'], D['zeta']], 1).astype(np.float32)
def risk(hl): return 1 - torch.exp(torch.sum(F.logsigmoid(-hl), 1))
class RO(nn.Module):                                                                          # same structure as h_hit in wm_train: linear readout per step, 48-frame hit = any step
    def __init__(s, d, de=0, w=None, b=None):
        super().__init__(); s.l = nn.Linear(d, 1); s.de = de
        if de: s.le = nn.Linear(de, 12)
        if w is not None: s.l.weight.data[:] = torch.from_numpy(w); s.l.bias.data[:] = torch.from_numpy(b)
    def forward(s, hs, e=None):
        hl = s.l(hs).squeeze(-1)
        if s.de: hl = hl + s.le(e)
        return hl
def fit(hs, e, tr, va, w=None, b=None, use_e=False, seed=0):
    torch.manual_seed(seed); m = RO(hs.shape[-1], e.shape[1] if use_e else 0, w, b).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    Xh, Xe, Y = hs.to(dev), e.to(dev), torch.from_numpy(H).to(dev); best, bad, bst = -1, 0, None
    for ep in range(200):
        m.train(); perm = torch.from_numpy(tr)[torch.randperm(len(tr))].to(dev)
        for i in range(0, len(perm), 256):
            bb = perm[i:i + 256]; r = risk(m(Xh[bb], Xe[bb])).clamp(1e-6, 1 - 1e-6); loss = F.binary_cross_entropy(r, Y[bb]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): a = roc_auc_score(H[va], risk(m(Xh[va], Xe[va])).cpu().numpy()) if len(np.unique(H[va])) > 1 else 0
        if a > best: best, bad, bst = a, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    m.load_state_dict(bst); m.eval(); return m
def pred(m, hs, e, idx):
    with torch.no_grad(): return risk(m(hs[idx].to(dev), e[idx].to(dev))).cpu().numpy()
out = {'readout_only': {}, 'probe': {}}
EN = torch.from_numpy((E - E[SP == 0].mean(0)) / (E[SP == 0].std(0) + 1e-6))
for d in ('door', 'flap', 'hang'):
    te = np.nonzero((SP == 1) & (DEV == d))[0]; res = {}
    for s in (0, 1, 2):
        L = np.load(f'{R}/runs/WpreS_{d}_s{s}_lat.npz'); hs = torch.from_numpy(L['hs']).float()
        res.setdefault('zero_shot', []).append(roc_auc_score(H[te], pred(RO(256, 0, L['w'], L['b']).to(dev), hs, EN, te)))
        Lf = np.load(f'{R}/runs/Wpre_all_s{s}_lat.npz')
        res.setdefault('full_wm_ref', []).append(roc_auc_score(H[te], pred(RO(256, 0, Lf['w'], Lf['b']).to(dev), torch.from_numpy(Lf['hs']).float(), EN, te)))
        srcs = np.unique(SRC[(SP == 0) & (DEV == d)]); rng = np.random.RandomState(100 + s); rng.shuffle(srcs)
        for f in (0.1, 0.25, 1.0):
            k = max(2, int(round(f * len(srcs)))); use = srcs[:k]; nv = max(1, int(round(0.15 * k))); vs = set(use[:nv]); ts = set(use[nv:])
            tr = np.nonzero((SP == 0) & (DEV == d) & np.isin(SRC, list(ts)))[0]; va = np.nonzero((SP == 0) & (DEV == d) & np.isin(SRC, list(vs)))[0]
            for ue in (False, True):
                m = fit(hs, EN, tr, va, L['w'], L['b'], ue, s); res.setdefault(f'ro{"+e" if ue else ""}_f{f}', []).append(roc_auc_score(H[te], pred(m, hs, EN, te)))
        print(d, s, {k: round(v[-1], 4) for k, v in res.items()}, flush=True)
    out['readout_only'][d] = {k: dict(mean=round(float(np.mean(v)), 4), seeds=[round(x, 4) for x in v]) for k, v in res.items()}
# (2) control-source probe (in-distribution Wpre_all backbone; kind = control-source class)
for s in (0, 1, 2):
    L = np.load(f'{R}/runs/Wpre_all_s{s}_lat.npz'); hs = L['hs'].astype(np.float32); tr = np.nonzero(SP == 0)[0]; te = np.nonzero(SP == 1)[0]
    feats = {'rollout_h': hs[:, :4].mean(1), 'fused_h0': L['h0'].astype(np.float32), 'exposure_e': E}
    for nm, X in feats.items():
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = (X - mu) / sd
        out['probe'].setdefault(f'src_auc_{nm}', []).append(round(roc_auc_score(KIND[te], logreg(X[tr], KIND[tr].astype(np.float32), X[te])), 4))
    P = np.load(f'{R}/runs/Wpre_all_s{s}.npz'); idx, p = P['idx'], P['p']
    for kd in np.unique(KIND):
        m = KIND[idx] == kd; out['probe'].setdefault(f'kind{kd}_auc', []).append(round(roc_auc_score(H[idx][m], p[m]), 4) if len(np.unique(H[idx][m])) > 1 else None)
        out['probe'].setdefault(f'kind{kd}_calib_pred_minus_rate', []).append(round(float(p[m].mean() - H[idx][m].mean()), 4)); out['probe'].setdefault(f'kind{kd}_n', []).append(int(m.sum()))
    Pe = [np.load(f'{R}/runs/E_all_s{s}.npz')]; ie, pe = Pe[0]['idx'], Pe[0]['p']
    for kd in np.unique(KIND):
        m = KIND[ie] == kd; out['probe'].setdefault(f'E_kind{kd}_auc', []).append(round(roc_auc_score(H[ie][m], pe[m]), 4) if len(np.unique(H[ie][m])) > 1 else None)
        out['probe'].setdefault(f'E_kind{kd}_calib_pred_minus_rate', []).append(round(float(pe[m].mean() - H[ie][m].mean()), 4))
print(json.dumps(out['probe'], indent=0)); json.dump(out, open(f'{R}/readout.json', 'w'), indent=1, ensure_ascii=False); print('READOUT_DONE')
